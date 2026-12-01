"""Pi-compatible LFM3 chat and the Hugging Face LoRA target set."""

from functools import cached_property
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint
from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call
from mlx_lm.utils import load_model, load_tokenizer

from ..endpoint import function_call
from ..trace import Turn
from .base import MLXPolicy, sampled_logprobs
from .lfm3_model import Model, ModelArgs


def model_classes(config):
    if config.get("model_type") != "lfm3":
        raise ValueError("This backend expects an LFM3 checkpoint")
    return Model, ModelArgs


class LFM3Policy(MLXPolicy):
    backend = "lfm3"
    serving_name = "lfm3-1.7b"
    default_rank = 32
    lora_scale = 2.0

    @staticmethod
    def load_checkpoint(location: Path):
        model, config = load_model(location, get_model_classes=model_classes)
        tokenizer = load_tokenizer(location, eos_token_ids=config.get("eos_token_id"))
        return model, tokenizer

    def configure_model(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, module in self.model.named_modules()
            if name.startswith("model.layers.")
            and isinstance(module, (nn.Linear, nn.QuantizedLinear))
        )

    @staticmethod
    def checkpointed_score(model: Model, turn: Turn) -> mx.array:
        inputs = mx.array(turn.input_ids[:-1])[None, :]
        hidden = model.model(inputs, checkpoint_layers=True)
        if model.args.tie_word_embeddings:
            head = model.model.embed_tokens
            project = head.as_linear
        else:
            head = project = model.lm_head

        def score(rows):
            return sampled_logprobs(project(rows)[0], turn)

        # Rematerialize the projection and FP32 normalization for sampled positions.
        score_rows = (
            checkpoint(head, score) if head.trainable_parameters() else mx.checkpoint(score)
        )
        return score_rows(hidden[:, len(turn.prompt_token_ids) - 1 :])

    def prompt_ids(self, messages: list[dict], tools: list[dict] | None, effort: str) -> list[int]:
        return self.render_prompt(
            messages, tools, enable_thinking=effort != "none", preserve_thinking=True
        )

    def parse_completion(self, tokens, tools, *, include_undeclared=False, effort="none") -> dict:
        if self.is_stop_token(tokens[-1]):
            tokens = tokens[:-1]
        return parse_completion(
            self.decode(tokens),
            tools,
            thinking=effort != "none",
            include_undeclared=include_undeclared,
        )

    @cached_property
    def thinking_markers(self):
        return tuple(
            tuple(self.tokenizer.encode(marker, add_special_tokens=False))
            for marker in ("<think>", "</think>")
        )

    def reasoning_token_count(self, prompt, completion, message):
        if "reasoning_content" not in message:
            return 0
        opening, closing = self.thinking_markers
        if len(opening) != 1 or len(closing) != 1:
            return None
        span = completion[:-1] if self.is_stop_token(completion[-1]) else completion
        if span[:1] == opening:
            span = span[1:]
        elif prompt[-1] != opening[0]:
            return None
        if closing[0] in span:
            span = span[: span.index(closing[0])]
        if self.decode(span).lstrip() != message["reasoning_content"]:
            return None
        return len(span)


def parse_completion(
    text: str, tools: list[dict], *, thinking=False, include_undeclared=False
) -> dict:
    message = {"role": "assistant", "content": None}
    text = text.lstrip()
    # The generation prompt already ends in <think> when reasoning is enabled.
    if thinking or text.startswith("<think>"):
        reasoning, _, text = text.removeprefix("<think>").partition("</think>")
        message["reasoning_content"] = reasoning

    allowed = {tool["function"]["name"] for tool in tools}
    content = []
    while "<tool_call>" in text:
        leading, _, body = text.partition("<tool_call>")
        content.append(leading)
        block, closing, text = body.partition("</tool_call>")
        if not closing:
            break
        try:
            call = parse_tool_call(block.strip(), tools)
        except ValueError:
            continue
        if include_undeclared or call["name"] in allowed:
            message.setdefault("tool_calls", []).append(
                function_call(call["name"], call["arguments"])
            )
    content.append(text)
    message["content"] = "".join(content).strip() or None
    return message
