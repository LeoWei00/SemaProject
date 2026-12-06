#!/usr/bin/env bash
# Figure 5(e) end to end: 3 runs per system (sequential, so systems do not compete for the GPU), metrics, plot.
# Prerequisites: data converted (convert_authors.py), `sema-v2` container with the patched Sema build,
# docker/ollama_relay.py running, Ollama serving gemma3:12b at 192.168.1.213:11434.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/miniforge3/envs/sema-v2/bin/python
# FlockMTL's llm_reduce goes through the schema-compat proxy (see figure5e/README.md, "FlockMTL investigation").
"$PY" -I docker/flock_schema_compat_proxy.py 11439 logs/flock_schema_compat_proxy.jsonl > logs/flock_schema_compat_proxy.log 2>&1 &
PROXY=$!
trap 'kill $PROXY' EXIT
sleep 1
for s in sema lotus flock; do
  "$PY" figure5e/code/run_q19_${s}.py --runs "${RUNS:-3}"
done
"$PY" figure5e/code/evaluate_q19.py
"$PY" figure5e/code/plot_figure5e.py
