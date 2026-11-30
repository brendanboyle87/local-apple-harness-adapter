# CacheGrad Phase 1

CacheGrad tests whether MLX can backpropagate through the same cache transitions used to generate tokens, while retaining less intermediate state. Each block reads a cache and writes a new one. During backward, a block receives gradients from its own scores and from later blocks that read its cache. Replaying the blocks recovers intermediates that were discarded after forward. A cache can give exactly the right scores even when detaching it prevents the prompt from getting credit.

- [Phase 2 investigation](phase2/README.md)
- [Phase 1 results and decision](results/README.md)
- [Shared full-attention KV experiment](slab-experiment.md)
- [Backward allocation and direct KV views](backward-profile.md)
- [Prior art and novelty assessment](prior-art.md)
- [Audit of the harness prototype](audit.md)
- [Hypotheses and rejection criteria](design.md)
- [Synthetic correctness and independent oracle](correctness/test_state.py)
- [Tiny Llama correctness and negative controls](correctness/test_tiny.py)
- [Local measurement runner](benchmarks/run.py)

The experiments reuse native MLX transforms and the harness's existing LFM3 model and MLX-LM cache classes. Research code and generated data live here. Temporary environments and timing logs live under the repository's ignored `runs/` directory.

## Reproduce on Apple Silicon

Run from the repository root. Use the repository's [memory preflight](../../AGENTS.md) before each model process. These commands assume Python 3.12 and the existing local Hugging Face snapshot. The locked environment was installed from cached dependencies without modifying the production environment or lockfile.

```sh
UV_PROJECT_ENVIRONMENT="$PWD/runs/cachegrad-venv" \
  uv sync --python 3.12 --frozen --extra apple --offline
UV_PROJECT_ENVIRONMENT="$PWD/runs/cachegrad-patched-venv" \
  uv sync --python 3.12 --frozen --extra apple --offline
uv pip install --python runs/cachegrad-patched-venv/bin/python 'mlx==0.32.5' --offline

cg=runs/cachegrad-venv/bin/python
patched=runs/cachegrad-patched-venv/bin/python
out=research/cachegrad/results
logs=runs/cachegrad-phase1
mkdir -p "$logs"
"$cg" -m pytest -q research/cachegrad/correctness tests/test_cached_score.py tests/test_lfm3_backend.py
"$cg" -m research.cachegrad.correctness.test_state
"$cg" -m research.cachegrad.benchmarks.cache_bytes
```

The preflight in this run found oMLX on loopback port 8767 with one model resident at 6.43 GiB. System swap was already about 2 GiB. The server was left alone. The host had 95% free by `memory_pressure -Q` and no other active trainer. The relevant earlier LFM3 allocator peak was 35.46 GiB at a substantially larger training setting. These short experiments had ample room under that observed bound. [Earlier LFM3 measurements](../../results/lfm3-pi-breadth/README.md)

```sh
# Check trainer and server processes and use each running server's status endpoint.
memory_pressure -Q
sysctl vm.swapusage
ps -Ao pid,comm,args | rg -i 'apple-harness|mlx|ollama|llama-server'
curl -fsS --max-time 4 http://127.0.0.1:8767/health

# Run one model process at a time, repeating the preflight before each.
MLX_SDPA_VJP_FALLBACK=0 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run tiny --output "$out/tiny.json" >"$logs/tiny.log" 2>&1

MLX_SDPA_VJP_FALLBACK=0 /usr/bin/time -l "$patched" \
  -m research.cachegrad.benchmarks.run tiny --fused-heads \
  --output "$out/tiny-fused.json" >"$logs/tiny-fused.log" 2>&1

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run lfm3 --output "$out/lfm3-bf16.json" >"$logs/lfm3-bf16.log" 2>&1

for precision in bf16 fp32 int4; do
  memory_pressure -Q
  curl -fsS --max-time 4 http://127.0.0.1:8767/health
  HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1 /usr/bin/time -l "$patched" \
    -m research.cachegrad.benchmarks.run lfm3 --precision "$precision" \
    --fixture "$out/lfm3-bf16.json" --output "$out/lfm3-$precision-patched.json" \
    >"$logs/lfm3-$precision-patched.log" 2>&1
done

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1 /usr/bin/time -l "$patched" \
  -m research.cachegrad.benchmarks.run lfm3 --profile \
  --output "$out/lfm3-profile.json" >"$logs/lfm3-profile.log" 2>&1

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=0 /usr/bin/time -l "$patched" \
  -m research.cachegrad.benchmarks.run lfm3 --profile --dense-only \
  --fixture "$out/lfm3-profile.json" \
  --output "$out/lfm3-profile-native-dense.json" >"$logs/lfm3-profile-native-dense.log" 2>&1
```

To reproduce the one-token native VJP failure on MLX 0.32.5, use the short BF16 fixture after setting up the patched environment. This command exits nonzero on the version tested here. [Observed error](results/native-cached-error.txt)

```sh
HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=0 "$patched" \
  -m research.cachegrad.benchmarks.run lfm3 --fixture "$out/lfm3-bf16.json" \
  --output "$out/lfm3-bf16-native.json"
```

The LFM3 prompt tails come from the shortest archived group 41 prompt, attempt 01, turn 0. The original prompt is 1,436 tokens with a 69-token completion. The experiment takes shorter prompt tails and generates new completions at the current weights. If the local archive is absent, the runner uses a deterministic text fixture and records a different prompt hash. Rerun the BF16 fixture in that case to pair the other precisions. The run uses `LiquidAI/LFM3-1.7B-MLX-bf16` snapshot `52041852d5b5c59bfe120c075d2744ab97959d91`. JSON records the weight blob, model revision, fixture hashes, seeds, target modules, software versions and block schedules.

## What the benchmark measures

The four methods share weights, exact input and target token IDs, signed token weights and temperature. The denominator is fixed at the total completion count. The dense checkpointed baseline uses standard MLX checkpointing per layer and rematerializes the head and log-probability calculation. All methods project only scored positions into the vocabulary. The unsegmented cached reference keeps one live cache in a single autodiff graph. Segmented replay uses fresh cache wrappers per block and returns floating tensors as explicit VJP outputs. The sampled-token audit compares scores to values recorded through MLX-LM `generate_step`.

MLX is lazy. Each method materializes parameters before running, synchronizes and resets allocator peak, and separately evaluates scores and gradients. The direct methods' forward time includes tracing both graphs. The segmented backward time includes midpoint replay and VJP tracing. Repeated benchmark rows have an unmeasured warm-up and alternating method order. Timings exclude model load, sampling, host transfers and logging.

- MLX allocator peak counts active allocations. Allocator cache bytes are the freed buffers retained by MLX for reuse and appear only in their own field.
- Resident MLX bytes are the active count immediately before each method. End-of-method footprint and RSS come from Darwin. RSS high-water and the whole-process footprint peak include model load, earlier methods and warm-up, so they cannot be attributed to a single method.
- The state and checkpoint fields count logical floating tensor payload and include reserved KV capacity. They can double-count shared storage and omit allocator workspace, intermediate arrays and Python objects. They exclude cotangents, which have a separate field. The dense layer boundary field is a shape estimate.
- The logits size is one projected tensor's payload and gradient size is the returned trainable-gradient payload. The forward-active and forward-peak fields include activations, but also weights, live caches and temporaries. No allocator attribution is available for an isolated physical activation peak.
- The runner records executed transition counts, repeated tokens and model layer calls. Attention work also depends on visible context and kernel shape, so repeated tokens are an overhead proxy.
