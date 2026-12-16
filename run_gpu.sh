#!/usr/bin/env bash
set -euo pipefail

stage="${1:-frozen}"
if [[ "$stage" == verify-export ]]; then
  if [[ $# -ne 3 || ! $3 =~ ^[[:xdigit:]]{64}$ ]]; then
    echo "Usage: bash run_gpu.sh verify-export SUBMISSION_CSV EXPECTED_SHA256" >&2
    exit 2
  fi
  if [[ ! -f "$2" ]]; then
    printf 'Submission file not found: %s\n' "$2" >&2
    exit 1
  fi
  actual=$(sha256sum < "$2")
  actual=${actual%% *}
  if [[ "$actual" != "${3,,}" ]]; then
    printf 'Submission SHA-256 mismatch for %s\nExpected: %s\nActual:   %s\n' "$2" "$3" "$actual" >&2
    exit 1
  fi
  printf 'Submission SHA-256 matches: %s\n' "$actual"
  exit 0
fi

cd "$(dirname "$0")"
if [[ "$stage" == infer ]]; then
  shift
  export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_TELEMETRY=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  exec "${PYTHON_BIN:-python}" -B -u -m retrieval.stage4_infer "$@"
fi
case "$stage" in
  frozen|train|dev) ;;
  *) printf '%s\n' 'Usage: bash run_gpu.sh [frozen|train|dev]' '       bash run_gpu.sh verify-export SUBMISSION_CSV EXPECTED_SHA256' >&2; exit 2 ;;
esac
python -c 'import torch; assert torch.cuda.is_available(), "Use a CUDA-enabled course environment"; print("Device:", torch.cuda.get_device_name(0), "| VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))'

if [[ ! -f runs/bm25-w2/dev/metrics.json ]]; then
  python experiment.py bm25 --title-weight 2
fi
if [[ "$stage" == frozen || "$stage" == dev ]]; then
  python experiment.py dense --model frozen
  python experiment.py fuse --model frozen
fi
if [[ "$stage" == train || "$stage" == dev ]]; then
  if [[ ! -f runs/negatives-train-w2.npz ]]; then
    python experiment.py mine
  fi
  python experiment.py train --batch-size "${TRAIN_BATCH_SIZE:-12}"
  python experiment.py dense --model tuned
  python experiment.py fuse --model tuned
fi
