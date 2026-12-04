#!/bin/bash
#SBATCH --job-name=verifier-ddev
#SBATCH --partition=rtx-devel
#SBATCH --qos=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Frozen guarded-v2 verifier on BM25 ddev, following the handoff README.
#   MODE=validate sbatch -A <account> scripts/verifier_ddev.sbatch   # steps 0-4, no full run
#   MODE=score    sbatch -A <account> scripts/verifier_ddev.sbatch   # full ddev, only after validate passed
# Set PROJECT_DIR, CACHE (model cache) and HANDOFF (unzipped handoff folder) if different.
set -euo pipefail
cd "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
source .venv-verifier/bin/activate
export HF_HUB_OFFLINE=1
CACHE=${CACHE:-$PWD/model_cache}
HANDOFF=${HANDOFF:-$PWD/outputs/handoff/handoffs/grounding/bm25/guarded-v2/handoff/verifier-handoff}
TREE=outputs/tree/nq_ddev_dpr_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl
PASSAGES=outputs/tree/passages_final.jsonl
REV=7ab48a9ef42f3c75b7098da485c13c3e756f1736
OUT=outputs/verifier/run_${SLURM_JOB_ID}
mkdir -p "$OUT" logs

echo "== environment (execution commit, python, packages, GPU) =="
git rev-parse HEAD | tee "$OUT/execution_commit.txt"
python --version; pip freeze > "$OUT/pip_freeze.txt"
nvidia-smi | tee "$OUT/nvidia_smi.txt"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

if [ "${MODE:-validate}" = validate ]; then
  echo "== 0. handoff checksums =="
  python - "$HANDOFF" <<'EOF'
import hashlib, json, sys, pathlib
d = pathlib.Path(sys.argv[1]); expected = json.loads((d / "sha256.json").read_text())
for name, h in expected.items():
    got = hashlib.sha256((d / name).read_bytes()).hexdigest()
    assert got == h, f"checksum mismatch: {name}"
print(f"checksums OK ({len(expected)} files)")
EOF

  echo "== 1. CPU reference command vs historical reference (environment drift) =="
  python -m verifier.experiment --inputs "$HANDOFF/validation_inputs.jsonl" --out "$OUT/ref_cpu.jsonl" \
    --cache-dir "$CACHE" --revision $REV --claim-mode guarded-v2
  python "$HANDOFF/compare_scores.py" "$HANDOFF/reference_scores.jsonl" "$OUT/ref_cpu.jsonl"

  echo "== 3. GPU vs CPU parity (same inputs, direct experiment.run) =="
  python -c "from verifier.experiment import run; run('$HANDOFF/validation_inputs.jsonl', '$OUT/ref_gpu.jsonl', '$CACHE', '$REV', 'guarded-v2', device='cuda')"
  python "$HANDOFF/compare_scores.py" "$OUT/ref_cpu.jsonl" "$OUT/ref_gpu.jsonl"

  echo "== 2. tree wrapper vs direct run, same device (GPU) =="
  python -m verifier.score_tree --tree $TREE --passages $PASSAGES --cache-dir "$CACHE" \
    --revision $REV --claim-mode guarded-v2 --device cuda \
    --validate-inputs "$HANDOFF/validation_inputs.jsonl" --out "$OUT/wrapper_check.jsonl"

  echo "== 4. wrapper special cases (roots, empty, invalid, missing passages) =="
  python -B -m unittest discover -s tests -p 'test_*.py'
  echo "All validation steps finished: read this log before MODE=score."
else
  echo "== full BM25 ddev scoring =="
  python -m verifier.score_tree --tree $TREE --passages $PASSAGES --cache-dir "$CACHE" \
    --revision $REV --claim-mode guarded-v2 --device cuda \
    --out outputs/verifier/bm25_ddev_guarded_v2.jsonl
fi
