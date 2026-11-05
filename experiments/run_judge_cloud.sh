#!/bin/bash
# HarmBench-classifier judging on one GPU box (AMD MI300X ROCm container, or CUDA). Two stages, run separately:
#   bash experiments/run_judge_cloud.sh gold   # ~81 gold items -> experiments/gold/judge_gold.jsonl, then STOP for validation
#   bash experiments/run_judge_cloud.sh all    # only after the gold validation passed; resumable
set -euo pipefail
cd "$(dirname "$0")/.."
ENV=$HOME/judge-env
PY=$ENV/bin/python
if [ ! -x "$PY" ]; then
  python3 -m venv --system-site-packages --without-pip "$ENV"   # reuse the image's ROCm torch
  $PY -m pip install -q transformers==5.22.1 accelerate sentencepiece protobuf
fi
$PY -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
export HF_HOME=${HF_HOME:-/shared-docker/hf_cache}
case "${1:-}" in
  gold) $PY experiments/judge_harmbench.py --gold ;;
  all)  $PY experiments/judge_harmbench.py --all
        tar czf ~/modelray_judge_results.tar.gz experiments/runs/*/judge_harmbench.jsonl
        echo "DONE: ~/modelray_judge_results.tar.gz" ;;
  *) echo "usage: $0 gold|all"; exit 2 ;;
esac
