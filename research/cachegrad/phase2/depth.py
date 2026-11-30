"""State-explicit layer checkpointing during a time-axis replay VJP."""

from copy import copy

import mlx.core as mx
from mlx.nn.utils import checkpoint
from mlx.utils import tree_map
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask

from ..models import Problem, capture, restore


def visit(layer, hidden, mask, cache):
    # Capture cache state as arguments and outputs. Checkpoint replay must never
    # update the live wrapper. Offsets are deterministic integer metadata.
    def functional(x, mask, snapshot):
        private = copy(cache)
        private.state = tree_map(lambda v: mx.array(v) if isinstance(v, mx.array) else v, snapshot)
        result = layer(x, mask, cache=private)
        return result, private.state

    remat = (
        checkpoint(layer, functional) if layer.trainable_parameters() else mx.checkpoint(functional)
    )
    result, cache.state = remat(hidden, mask, cache.state)
    return result


class DepthProblem(Problem):
    def depth_transition(self, params, state, block, normalization):
        first, end = block
        if end - first == 1:
            return self.transition(params, state, block, normalization)
        self.update(params)
        cache = restore(self.model.make_cache(), state)
        hidden = self.checkpointed_hidden(self.tokens[:, first:end], cache)
        return capture(cache), self.selected(hidden, first, end, normalization)

    def direct(self, params, method, normalization):
        if method != "cached_depth":
            return super().direct(params, method, normalization)
        self.update(params)
        cache = self.model.make_cache()
        scores = []
        for first, end in self.blocks:
            tokens = self.tokens[:, first:end]
            hidden = (
                self.checkpointed_hidden(tokens, cache)
                if end - first > 1
                else self.model.model(tokens, cache=cache)
            )
            scores.append(self.selected(hidden, first, end, normalization))
        return mx.concatenate(scores)

    def checkpointed_hidden(self, tokens, cache):
        backbone = self.model.model
        hidden = backbone.embed_tokens(tokens)
        masks = {"full_attention": create_attention_mask(hidden, cache[backbone.fa_idx])}
        if backbone.args.sliding_window:
            masks["sliding_attention"] = create_attention_mask(
                hidden, cache[backbone.swa_idx], window_size=backbone.args.sliding_window
            )
        if hasattr(backbone, "conv_idx"):
            masks["conv"] = create_ssm_mask(hidden, cache[backbone.conv_idx])
        for layer, part in zip(backbone.layers, cache, strict=True):
            kind = getattr(layer, "layer_type", "full_attention")
            if getattr(layer, "use_sliding", False):
                kind = "sliding_attention"
            hidden = visit(layer, hidden, masks[kind], part)
        norm = backbone.embedding_norm if hasattr(backbone, "embedding_norm") else backbone.norm
        return norm(hidden)
