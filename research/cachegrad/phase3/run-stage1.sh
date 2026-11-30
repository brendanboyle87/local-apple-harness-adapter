#!/bin/zsh
# Run from the repo root. Review the archived workload envelopes before starting.
set -e
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/runs/lfm3-breadth/engine"
work=runs/cachegrad-phase3
results=research/cachegrad/phase3/results
historical=runs/cachegrad-venv/bin/python
patched=runs/cachegrad-patched-venv/bin/python
mkdir -p "$work"

preflight() {
  local label=$1 memory workers free
  memory=$(memory_pressure -Q)
  workers=$(ps -Ao comm,args | awk '
    $1 !~ /(^|\/)(awk|zsh|bash)$/ && (/mlx.*train|apple-harness .*train|phase3\.(replay|policy_eval)/)
  ')
  {
    print -r -- "$memory"
    sysctl vm.swapusage
    print -r -- "$workers"
    curl -fsS --max-time 4 http://127.0.0.1:8767/health || true
    print
  } >"$work/$label-preflight.log"
  free=$(print -r -- "$memory" | awk '/System-wide memory free percentage/ {print $NF + 0}')
  if [[ -z "$free" || "$free" -lt 75 || -n "$workers" ]]; then
    cat "$work/$label-preflight.log" >&2
    return 1
  fi
}

guarded() {
  local fixture=$1 label=$2 python=$3 module=$4
  shift 4
  preflight "$fixture-$label"
  local guard="$results/$fixture/$label-guard.json"
  mkdir -p "$results/$fixture"
  "$python" -m research.cachegrad.phase2.guard --limit-gib 68 --output "$guard" -- \
    "$python" -m "research.cachegrad.phase3.$module" "$fixture" "$@" \
    >"$work/$fixture-$label.log" 2>&1
}

policy_only=false
if [[ "$1" = --policy-only ]]; then
  policy_only=true
  shift
fi
for fixture in "$@"; do
  if [[ "$policy_only" = false ]]; then
    for arm in A B C; do
      [[ -f "$results/$fixture/$arm.json" ]] && continue
      export MLX_SDPA_VJP_FALLBACK=0
      python=$patched
      [[ "$arm" = A ]] && python=$historical
      [[ "$arm" = C ]] && export MLX_SDPA_VJP_FALLBACK=1
      guarded "$fixture" "$arm" "$python" replay "$arm"
    done
  fi
  if [[ ! -f "$results/$fixture/policy.json" ]]; then
    for arm in A B C; do
      [[ -f "$work/$fixture/$arm.safetensors" ]]
    done
    export MLX_SDPA_VJP_FALLBACK=0
    guarded "$fixture" policy "$patched" policy_eval
  fi
done
