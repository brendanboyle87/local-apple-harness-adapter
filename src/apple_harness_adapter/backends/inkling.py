"""LoRA and chat support for looped Inkling 2 Mini checkpoints."""

import json
from contextlib import contextmanager
from functools import partial
from math import isfinite

import mlx.core as mx
from mlx.nn.utils import checkpoint
from mlx.utils import tree_unflatten
from mlx_lm import load
from mlx_lm.layers.moe import SwitchLinear
from mlx_lm.models.inkling2 import layers
from mlx_lm.utils import dequantize_model

from .base import MLXPolicy
from .inkling_chat import parse_completion
from .inkling_journal import JournaledTurn, JournalPrefill
from .inkling_score import CachedScoringDrift, CachedTurn, PromptPrefix, _CacheState
from .inkling_shared_prompt import shared_prompt_gradients


@contextmanager
def checkpoint_decoder_layers():
    """Recompute each decoder visit during backward, including its LoRA parameters."""
    decoder = layers.DecoderLayer
    forward = decoder.__call__

    def checkpointed(layer, *args, **kwargs):
        bound_forward = partial(forward, layer)
        if kwargs.get("cache") is not None:
            return bound_forward(*args, **kwargs)
        return checkpoint(layer, bound_forward)(*args, **kwargs)

    # Inkling's sliding and full attention layers share this method. Keep the
    # patch scoped to gradient evaluation so generation uses the normal path.
    decoder.__call__ = checkpointed
    try:
        yield
    finally:
        decoder.__call__ = forward


def differentiable_router(router, hidden_states):
    scores = mx.sigmoid(hidden_states.astype(mx.float32) @ router.weight.T)
    # Expert selection is discrete. MLX can differentiate the gathered weights only
    # when the indices are detached from the graph.
    ranking = mx.stop_gradient(scores + router.e_score_correction_bias)
    indices = mx.argpartition(-ranking, kth=router.top_k - 1, axis=-1)[..., : router.top_k]
    weights = mx.take_along_axis(scores, indices, axis=-1)
    return indices, router.routed_scaling_factor * (
        weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    )


class InklingPolicy(MLXPolicy):
    backend = "inkling"
    serving_name = "inkling-2-mini"
    allow_legacy_adapter = True
    checkpoint_layers = staticmethod(checkpoint_decoder_layers)
    _prefill_prefix = None

    def _language_model(self):
        if self.model.model_type != "inkling2_loop":
            raise ValueError("This backend expects a looped Inkling 2 Mini checkpoint")
        language_model = self.model.model.language_model
        if not language_model.args.loop_config:
            raise ValueError("This backend expects a looped Inkling 2 Mini checkpoint")

        # Use the MLX reference operations for both sampling and training.
        layers._use_kernels = lambda: False
        return language_model

    def configure_model(self) -> tuple[str, ...]:
        language_model = self._language_model()
        layers.TopKRouter.__call__ = differentiable_router
        core = language_model.args.loop_core
        return (f"model.language_model.layers.{core.stop - 1}.self_attn.o_proj",)

    @property
    def target(self) -> str:
        return self.targets[0]

    def prompt_ids(self, messages: list[dict], tools: list[dict] | None, effort: str) -> list[int]:
        return self.render_prompt(messages, tools, reasoning_effort=effort)

    def toy_prompt_ids(self, messages: list[dict]) -> list[int]:
        return super().toy_prompt_ids(messages) + self.tokenizer.encode(
            "<|message_model|><|content_text|>", add_special_tokens=False
        )

    def toy_answer(self, tokens: tuple[int, ...]) -> str:
        return self.decode(tokens).split("<|")[0].strip().lower()

    def parse_completion(self, tokens, tools, *, include_undeclared=False, effort="none") -> dict:
        return parse_completion(self.decode(tokens), tools, include_undeclared=include_undeclared)

    def cached_gradient(self, turn, advantage, block_size, max_logprob_drift):
        largest_drift = 0.0
        while True:
            try:
                scorer = CachedTurn(self, turn, block_size, prefill=self._prefill_prefix)
                loss, drift, grad = scorer.loss_and_grad(advantage, max_logprob_drift)
                return loss, drift, grad, block_size, max(largest_drift, drift)
            except CachedScoringDrift as exc:
                if block_size == 1 or not isfinite(exc.drift):
                    raise
                largest_drift = max(largest_drift, exc.drift)
                block_size //= 2


class InklingPiPolicy(InklingPolicy):
    """Attention LoRA on each physical decoder layer of Inkling 2 Mini."""

    backend = "inkling-pi"
    allow_legacy_adapter = False
    default_rank = 32
    lora_scale = 2.0
    _journal_scoring = False
    _journal_prefill = None

    @contextmanager
    def journal_scoring(self, *, reuse_prefill=False):
        previous, previous_prefill = self._journal_scoring, self._journal_prefill
        self._journal_scoring = True
        self._journal_prefill = JournalPrefill(self.prefill_step_size) if reuse_prefill else None
        try:
            yield
        finally:
            self._journal_scoring = previous
            self._journal_prefill = previous_prefill

    def cached_gradient(self, turn, advantage, block_size, max_logprob_drift):
        if not self._journal_scoring:
            return super().cached_gradient(turn, advantage, block_size, max_logprob_drift)
        if block_size != 1:
            raise ValueError("Inkling's cache journal requires one-token scoring")
        scorer = JournaledTurn(self, turn, journal_prefill=self._journal_prefill)
        loss, drift, grad = scorer.loss_and_grad(advantage, max_logprob_drift)
        return loss, drift, grad, block_size, drift

    def shared_prompt_gradient(self, turns, max_logprob_drift, *, checkpoint=None):
        entries = [
            (JournaledTurn(self, turn), advantage, weight) for turn, advantage, weight in turns
        ]
        initial = _CacheState.capture(self.model.make_cache())
        flat, drift, chunks = shared_prompt_gradients(
            entries, initial, self.prefill_step_size, max_logprob_drift, checkpoint=checkpoint
        )
        parameters = entries[0][0].parameters
        return tree_unflatten(list(zip(parameters, flat, strict=True))), drift, chunks

    @contextmanager
    def reuse_prompt_prefill(self):
        previous = self._prefill_prefix
        self._prefill_prefix = PromptPrefix(self.prefill_step_size)
        try:
            yield
        finally:
            self._prefill_prefix = previous

    def sample(self, prompt: list[int], limit: int, temperature: float):
        prefix = self._prefill_prefix
        if prefix is None:
            return super().sample(prompt, limit, temperature)

        cache = self.model.make_cache()
        reused, state = prefix.match(prompt)
        if state is not None:
            state.restore(cache, state.tensors)

        def remember(end):
            if end % prefix.step_size == 0:
                prefix.remember(prompt, end, _CacheState.capture(cache))

        return self._sample(
            prompt, limit, temperature, prefix_tokens=reused, prompt_cache=cache, on_prefill=remember
        )

    @staticmethod
    def load_checkpoint(location):
        with (location / "config.json").open(encoding="utf-8") as source:
            config = json.load(source)
        if (config.get("quantization_config") or {}).get("quant_method") != "modelopt":
            return load(str(location))

        model, tokenizer = load(str(location), lazy=True)
        dequantize_model(model)
        # The Transformers training loader materializes the native expert values as BF16.
        for _, module in model.named_modules():
            if isinstance(module, SwitchLinear):
                module.weight = module.weight.astype(mx.bfloat16)
                mx.eval(module.weight)
        mx.eval(model.parameters())
        mx.clear_cache()
        return model, tokenizer

    def configure_model(self) -> tuple[str, ...]:
        language_model = self._language_model()
        return tuple(
            f"model.language_model.layers.{index}.self_attn.{projection}_proj"
            for index in range(len(language_model.layers))
            for projection in "qkvo"
        )
