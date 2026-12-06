#!/usr/bin/env bash
# Figure 5(f) end to end: 3 runs per system (sequential, so systems do not compete for the GPU), metrics, plots.
# Prerequisites: data converted (convert_authors.py), `sema-v2` container with the patched Sema build,
# docker/ollama_relay.py running, Ollama serving gemma3:12b at 192.168.1.213:11434.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/miniforge3/envs/sema-v2/bin/python
"$PY" figure5f/code/run_q20_sema.py --runs "${RUNS:-3}"
"$PY" figure5f/code/run_q20_lotus.py --runs "${RUNS:-3}"                     # original LOTUS script (main figure)
"$PY" figure5f/code/run_q20_lotus.py --runs "${RUNS:-3}" --candidates sema   # supplementary lotus-aligned
"$PY" figure5f/code/evaluate_q20.py
"$PY" figure5f/code/plot_figure5f.py
