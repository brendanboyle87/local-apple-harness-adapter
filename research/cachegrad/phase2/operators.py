"""Isolate representative operator VJPs at the Phase 1 peak prefill block."""

import argparse
import fcntl
import json
from copy import copy
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask

from ..benchmarks.run import lfm3_model, lfm3_problem, provenance, system
from ..models import capture, restore
from ..segmented import State
from .workload import read


def operator_vjp(op, hidden, mask=None, cache=None):
    flattened = tree_flatten(op.trainable_parameters())
    names = [key for key, _ in flattened]
    params = [value for _, value in flattened]
    state = capture([cache]) if cache is not None else State(())
    mx.eval(hidden, state.tensors)
    mx.synchronize()
    mx.clear_cache()
    entry = mx.get_active_memory()
    mx.reset_peak_memory()

    def forward(x, *args):
        if names:
            op.update(tree_unflatten(list(zip(names, args[: len(names)], strict=True))))
        if cache is None:
            return [op(x)]
        private = copy(cache)
        restore([private], State(args[len(names) :], state.metadata))
        return [op(x, mask=mask, cache=private)]

    try:
        [y], gradients = mx.vjp(
            forward,
            [hidden, *params, *state.tensors],
            [mx.full(hidden.shape, 0.001, dtype=hidden.dtype)],
        )
        mx.eval(y)
        forward_active = mx.get_active_memory()
        forward_peak = mx.get_peak_memory()
        mx.eval(gradients)
        mx.synchronize()
        return {
            "entry": entry,
            "forward_active": forward_active,
            "forward_peak": forward_peak,
            "peak": mx.get_peak_memory(),
            "input_payload": hidden.nbytes,
            "cache_payload": state.nbytes,
            "gradient_payload": sum(x.nbytes for x in gradients),
        }
    finally:
        if names:
            op.update(tree_unflatten(flattened))


def main(output):
    before = system()
    model, tokenizer = lfm3_model("bf16")
    case = read(Path("research/cachegrad/results/slabs-lfm3-profile.json"))["cases"][-1]
    p, _, _ = lfm3_problem(model, tokenizer, (1024, 32, 256, 1), case["completions"])
    state = capture(model.make_cache())
    for block in p.blocks[:3]:
        state, scores = p.transition(p.parameters, state, block, "sampler")
        mx.eval(state.tensors, scores)
    cache = restore(model.make_cache(), state)
    first, end = p.blocks[3]
    backbone = model.model
    hidden = backbone.embed_tokens(p.tokens[:, first:end])
    masks = {
        "full_attention": create_attention_mask(hidden, cache[backbone.fa_idx]),
        "sliding_attention": create_attention_mask(
            hidden, cache[backbone.swa_idx], window_size=backbone.args.sliding_window
        ),
        "conv": create_ssm_mask(hidden, cache[backbone.conv_idx]),
    }
    rows = {}
    for index, (layer, part) in enumerate(zip(backbone.layers, cache, strict=True)):
        kind = layer.layer_type
        mask = masks[kind]
        if kind not in rows:
            op = layer.conv if kind == "conv" else layer.self_attn
            rows[kind] = {
                "layer": index,
                **operator_vjp(op, layer.operator_norm(hidden), mask, part),
            }
        if "mlp" not in rows:
            rows["mlp"] = {
                "layer": index,
                **operator_vjp(layer.feed_forward, layer.ffn_norm(hidden)),
            }
        if len(rows) == 4:
            break
        hidden = layer(hidden, mask, cache=part)
        mx.eval(hidden)
    output.write_text(
        json.dumps(
            {
                **provenance(),
                "system_before": before,
                "system_after": system(),
                "block": [first, end],
                "operators": rows,
                "cotangent_scalar": 0.001,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    with Path("runs/.lfm3-workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(parser.parse_args().output)
