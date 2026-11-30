"""Matched dense and cached scoring for the two Phase 1 MLX-LM models."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx.nn.utils import checkpoint as module_checkpoint
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
from mlx_lm.models.llama import Model, ModelArgs

from .segmented import State, segmented
from .slabs import slabbed


def capture(cache):
    # Keep structural metadata immutable, including integer arrays out of the VJP.
    tensors, names, static = [], [], []
    for name, value in tree_flatten([part.state for part in cache]):
        if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
            names.append(name)
            tensors.append(mx.array(value))
        else:
            static.append((name, mx.array(value) if isinstance(value, mx.array) else value))
    return State(tuple(tensors), (tuple(names), tuple(static)))


def restore(cache, state):
    names, static = state.metadata
    values = tree_unflatten([*static, *zip(names, state.tensors, strict=True)])
    for part, snapshot in zip(cache, values, strict=True):
        part.state = tree_map(lambda x: mx.array(x) if isinstance(x, mx.array) else x, snapshot)
    return cache


def logprobs(logits, targets, temperature, normalization):
    logits = logits[0]
    if normalization == "fp32":
        scaled = logits.astype(mx.float32) / temperature
    else:
        scaled = (logits - mx.logsumexp(logits, keepdims=True)) / temperature
    chosen = mx.take_along_axis(scaled, targets[:, None], axis=-1)[:, 0]
    return (chosen - mx.logsumexp(scaled, axis=-1)).astype(mx.float32)


def spans(prompt, completion, prefill, decode):
    start = prompt - 1
    ranges = [(0, start, prefill), (start, start + completion, decode)]
    return [(i, min(i + size, hi)) for first, hi, size in ranges for i in range(first, hi, size)]


class Problem:
    def __init__(self, model, tokens, targets, weights, start, blocks, temperature=0.8):
        self.model = model
        self.tokens = tokens
        self.targets = targets
        self.weights = weights
        self.start = start
        self.blocks = blocks
        self.temperature = temperature
        self.names, self.parameters = zip(*tree_flatten(model.trainable_parameters()), strict=True)
        self.checkpointed_layers = [
            module_checkpoint(layer) if layer.trainable_parameters() else mx.checkpoint(layer)
            for layer in model.layers
        ]
        # The head can be frozen or tied, or a separate trainable module.
        self.head = getattr(model, "lm_head", None)
        if any(
            type(part) not in (KVCache, RotatingKVCache, ArraysCache) for part in model.make_cache()
        ):
            raise ValueError("This experiment accepts only the tested MLX-LM cache classes")

    def update(self, params):
        self.model.update(tree_unflatten(list(zip(self.names, params, strict=True))))

    def dense_hidden(self, checkpoint):
        if not checkpoint:
            return self.model.model(self.tokens)
        backbone = self.model.model
        hidden = backbone.embed_tokens(self.tokens)
        masks = {"full_attention": create_attention_mask(hidden, None), "conv": None}
        if backbone.args.sliding_window:
            masks["sliding_attention"] = create_attention_mask(
                hidden, None, window_size=backbone.args.sliding_window
            )
        for layer, operation in zip(backbone.layers, self.checkpointed_layers, strict=True):
            attention = (
                "sliding_attention" if getattr(layer, "use_sliding", False) else "full_attention"
            )
            kind = getattr(layer, "layer_type", attention)
            hidden = operation(hidden, masks[kind], cache=None)
        norm = backbone.norm if hasattr(backbone, "norm") else backbone.embedding_norm
        return norm(hidden)

    def selected(self, hidden, first, end, normalization, head_checkpoint=False):
        first_scored = max(first, self.start)
        if first_scored >= end:
            return mx.zeros((end - first,), dtype=mx.float32)
        rows = hidden[:, first_scored - first :]
        head = self.head if self.head is not None else self.model.model.embed_tokens
        projection = head if self.head is not None else head.as_linear

        def score(rows):
            return logprobs(
                projection(rows), self.targets[first_scored:end], self.temperature, normalization
            )

        # Rematerialize the normalization together with the vocabulary projection.
        if head_checkpoint:
            score = (
                module_checkpoint(head, score)
                if head.trainable_parameters()
                else mx.checkpoint(score)
            )
        values = score(rows)
        return mx.pad(values, [(first_scored - first, 0)])

    def transition(self, params, state, block, normalization):
        first, end = block
        self.update(params)
        cache = restore(self.model.make_cache(), state)
        hidden = self.model.model(self.tokens[:, first:end], cache=cache)
        return capture(cache), self.selected(hidden, first, end, normalization)

    def direct(self, params, method, normalization):
        self.update(params)
        if method in ("dense", "checkpointed"):
            checkpoint = method == "checkpointed"
            hidden = self.dense_hidden(checkpoint)
            return self.selected(hidden, 0, self.tokens.size, normalization, checkpoint)
        # Reference uses one fresh live cache, with no capture, restore or replay.
        cache = self.model.make_cache()
        predictions = []
        for first, end in self.blocks:
            hidden = self.model.model(self.tokens[:, first:end], cache=cache)
            predictions.append(self.selected(hidden, first, end, normalization))
            detached_types = {
                "detached_kv": (KVCache, RotatingKVCache),
                "detached_conv": (ArraysCache,),
            }
            for part in cache:
                detach_prefix = end == self.start and isinstance(
                    part, detached_types.get(method, ())
                )
                if method == "detached" or detach_prefix:
                    part.state = tree_map(
                        lambda v: mx.stop_gradient(v) if isinstance(v, mx.array) else v,
                        part.state,
                    )
        return mx.concatenate(predictions)

    def run(self, method, normalization="fp32", *, profile_backward=False):
        mx.synchronize()
        mx.clear_cache()
        resident = mx.get_active_memory()
        mx.reset_peak_memory()
        try:
            if method in ("slabbed", "slab_views", "slab_depth"):
                scores, gradients, timing = slabbed(
                    self,
                    normalization,
                    capture,
                    use_views=method != "slabbed",
                    profile_backward=profile_backward,
                    backward_transition=self.depth_transition if method == "slab_depth" else None,
                )
            elif method in ("segmented", "flat_snapshots"):

                def replay(params, state, block):
                    return self.transition(params, state, block, normalization)

                scores, gradients, timing = segmented(
                    replay,
                    self.parameters,
                    capture(self.model.make_cache()),
                    self.blocks,
                    self.weights,
                    save_every_boundary=method == "flat_snapshots",
                )
            else:
                started = perf_counter()

                def score(*params):
                    return [self.direct(params, method, normalization)]

                [scores], gradients = mx.vjp(score, list(self.parameters), [self.weights])
                mx.eval(scores)
                forward = perf_counter() - started
                forward_peak = mx.get_peak_memory()
                forward_active = mx.get_active_memory()
                started = perf_counter()
                mx.eval(gradients)
                timing = {
                    "forward_seconds": forward,
                    "backward_seconds": perf_counter() - started,
                    "forward_peak_mlx_bytes": forward_peak,
                    "active_after_forward_mlx_bytes": forward_active,
                    "forward_calls": 1 if method in ("dense", "checkpointed") else len(self.blocks),
                    "recomputed_model_layer_calls": (
                        len(self.model.layers) if method == "checkpointed" else 0
                    ),
                    "recomputed_head_calls": int(method == "checkpointed"),
                }
            mx.synchronize()
            peak = mx.get_peak_memory()
            if "backward_phases" in timing:
                peak = max(
                    timing["forward_peak_mlx_bytes"],
                    *(
                        entry[phase]["peak_bytes"]
                        for entry in timing["backward_phases"]
                        for phase in ("prefix", "vjp")
                    ),
                )
            # Shape-based size of a single logits tensor. Graph and allocator may retain more.
            positions = (
                self.tokens.size - self.start
                if method in ("dense", "checkpointed")
                else max(end - max(first, self.start) for first, end in self.blocks)
            )
            embedding = self.model.model.embed_tokens
            dtype_bytes = (
                embedding.weight.itemsize
                if mx.issubdtype(embedding.weight.dtype, mx.floating)
                else embedding.scales.itemsize
            )
            stats = {
                **timing,
                "peak_mlx_bytes": peak,
                "resident_mlx_bytes": resident,
                "active_end_mlx_bytes": mx.get_active_memory(),
                "allocator_cache_end_bytes": mx.get_cache_memory(),
                "gradient_bytes": sum(v.nbytes for v in gradients),
                "largest_logits_tensor_bytes": positions * self.model.args.vocab_size * dtype_bytes,
            }
            if method == "checkpointed":
                stats["layer_boundary_payload_bytes"] = (
                    (len(self.model.layers) + 1)
                    * self.tokens.size
                    * self.model.args.hidden_size
                    * dtype_bytes
                )
            if method in ("segmented", "flat_snapshots", "slabbed", "slab_views", "slab_depth"):
                stats["recomputed_model_layer_calls"] = len(self.model.layers) * (
                    stats["midpoint_calls"] + stats["vjp_calls"]
                )
            stats["total_seconds"] = stats["forward_seconds"] + stats["backward_seconds"]
            return scores, dict(zip(self.names, gradients, strict=True)), stats
        finally:
            self.update(self.parameters)


def comparison(measured, reference):
    delta = np.asarray(measured, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    difference = delta - ref
    dn, rn = np.linalg.norm(delta), np.linalg.norm(ref)
    err = np.linalg.norm(difference)
    return {
        "reference_l2": float(rn),
        "relative_l2": float(err / rn) if rn else None,
        "absolute_l2": float(err),
        "max_absolute": float(np.max(np.abs(difference))),
        "cosine": float(np.dot(delta, ref) / (dn * rn)) if dn and rn else None,
    }


def to_host(scores, gradients, stats):
    return (
        np.array(scores),
        {k: np.array(v.astype(mx.float32)) for k, v in gradients.items()},
        stats,
    )


def compare_outputs(actual, expected, weights):
    scores, grad, _ = actual
    ref, ref_grad, _ = expected
    diff = scores[weights != 0] - ref[weights != 0]
    return {
        "loss_absolute": float(abs(np.dot(scores - ref, weights.astype(np.float64)))),
        "scores_max_absolute": float(np.abs(diff).max()),
        "scores_rms": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
        "gradient": comparison(
            np.concatenate([v.ravel() for v in grad.values()]),
            np.concatenate([v.ravel() for v in ref_grad.values()]),
        ),
        "per_parameter": {name: comparison(grad[name], ref_grad[name]) for name in grad},
    }


def assert_agreement(actual, expected, weights, *, score_atol, grad_rtol, grad_atol):
    metrics = compare_outputs(actual, expected, weights)
    assert metrics["scores_max_absolute"] <= score_atol, metrics["scores_max_absolute"]
    assert metrics["loss_absolute"] <= score_atol * np.abs(weights).sum()
    for name, record in metrics["per_parameter"].items():
        assert record["absolute_l2"] <= grad_atol + grad_rtol * record["reference_l2"], (
            name,
            record,
        )
    return metrics


TINY_TOLERANCES = dict(score_atol=8e-6, grad_rtol=4e-4, grad_atol=2e-6)


def tiny_problem(prompt, completion, prefill, decode, *, fused_heads=False):
    mx.random.seed(733)
    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=128 if fused_heads else 64,
            num_hidden_layers=3,
            intermediate_size=384 if fused_heads else 192,
            num_attention_heads=2 if fused_heads else 4,
            num_key_value_heads=1 if fused_heads else 2,
            rms_norm_eps=1e-5,
            vocab_size=128,
            tie_word_embeddings=False,
        )
    )
    model.eval()
    mx.eval(model.parameters())
    length = prompt + completion - 1
    inputs = [3] * (prompt - 1) + [17 + i * 7 % 101 for i in range(completion)]
    targets = [0] * (prompt - 1) + [5 + i * 11 % 103 for i in range(completion)]
    weights = [0.0] * (prompt - 1) + [
        (-1) ** i * (1 + i % 3) / completion for i in range(completion)
    ]
    assert length == len(inputs)
    return Problem(
        model,
        mx.array([inputs]),
        mx.array(targets),
        mx.array(weights),
        prompt - 1,
        spans(prompt, completion, prefill, decode),
    )
