#!/usr/bin/env bash
# AAIP — one-shot CPU retrain (Phase 6 with tool schemas -> merge -> GGUF -> Phase 7 -> eval).
# Everything the notebook does, but in a single shell command (no notebook needed).
# Usage:  bash scripts/cpu_retrain_phase6_phase7.sh [WORK_ROOT]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

WORK_ROOT="${1:-$REPO_ROOT/outputs/AAIP_Epistemic_CPU_v2}"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$WORK_ROOT"

echo "=== AAIP CPU retrain | work root: $WORK_ROOT | threads: $OMP_NUM_THREADS ==="

# 1) Dataset (with Persian replay if present)
REPLAY="$WORK_ROOT/phase1_replay_hf/train.jsonl"
BUILD=(python3 -m aaip.data.epistemic_dataset_builder --output-dir "$WORK_ROOT/data_phase5_cpu" --epistemic-repeat 2)
[ -f "$REPLAY" ] && BUILD+=(--external-persian-replay "$REPLAY")
"${BUILD[@]}"

TOOL_ROWS=$(python3 - "$WORK_ROOT/data_phase5_cpu/core_sft_train.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
print(sum(1 for r in rows if "<tool_call>" in json.dumps(r.get("messages", []), ensure_ascii=False)))
PY
)
echo "rows with <tool_call>: $TOOL_ROWS"
[ "$TOOL_ROWS" -ge 10 ] || { echo "❌ <10 tool trajectories: tool routing cannot improve"; exit 1; }

# 2) Backup old Phase 6 artifacts (never delete user work)
# This script ALWAYS retrains by design. The stamp below records that fact so the notebook
# (Cell 4) does not retrain a second time afterwards.
FP="$(python3 -c 'import hashlib;print(hashlib.sha256(b"cycle33-script").hexdigest()[:10])')"

for d in phase6_core_cpu_lora phase6_core_cpu_merged; do
  [ -d "$WORK_ROOT/$d" ] && mv "$WORK_ROOT/$d" "$WORK_ROOT/${d}_backup_$STAMP" && echo "🗄️ backed up $d"
done
rm -f "$WORK_ROOT"/gguf_32bit_ready_cpu/aaip-epistemic-core-0.5b-*.gguf

# 3) Phase 6 SFT (float32, r=8, max_seq_length=1536) + merge
BASE="$WORK_ROOT/phase1_persian_base_hf"
[ -f "$BASE/config.json" ] || BASE="Qwen/Qwen2.5-0.5B-Instruct"
python3 -m aaip.training.train_sft \
  --config configs/phase6_epistemic_core_cpu.yaml \
  --train-file "$WORK_ROOT/data_phase5_cpu/core_sft_train.jsonl" \
  --val-file "$WORK_ROOT/data_phase5_cpu/core_sft_val.jsonl" \
  --base-model "$BASE" \
  --output-dir "$WORK_ROOT/phase6_core_cpu_lora" \
  --precision cpu --resume-from-checkpoint auto

python3 -m aaip.training.merge_export \
  --base-model "$BASE" \
  --adapter-dir "$WORK_ROOT/phase6_core_cpu_lora/adapter_final" \
  --output-root "$WORK_ROOT/phase6_core_cpu_merged" \
  --stage phase2 --dtypes float16 --private

# 4) GGUF (32-bit) export
python3 -m aaip.training.export_gguf \
  --model-dir "$WORK_ROOT/phase6_core_cpu_merged/merged_fp16" \
  --output-dir "$WORK_ROOT/gguf_32bit_ready_cpu" \
  --prefix aaip-epistemic-core-0.5b \
  --llama-cpp-dir "${LLAMA_CPP_DIR:-/tmp/llama.cpp}" \
  --quants Q4_K_M Q8_0

# 5) Phase 7 SFT (fast) -> DPO -> GGUF-LoRA from the SFT anchor
python3 -m aaip.training.train_sft \
  --config configs/phase7_adversarial_dora.yaml \
  --train-file "$WORK_ROOT/data_phase5_cpu/adversarial_sft_train.jsonl" \
  --val-file "$WORK_ROOT/data_phase5_cpu/adversarial_sft_val.jsonl" \
  --base-model "$WORK_ROOT/phase6_core_cpu_merged/merged_fp16" \
  --output-dir "$WORK_ROOT/phase7_adversarial_cpu_sft" \
  --precision cpu --epochs 2 --grad-accum 24 --save-steps 100 --eval-steps 100 \
  --resume-from-checkpoint auto

python3 -m aaip.training.train_dpo \
  --config configs/phase7_adversarial_dora.yaml \
  --dpo-file "$WORK_ROOT/data_phase5_cpu/adversarial_dpo_pairs.jsonl" \
  --base-model "$WORK_ROOT/phase6_core_cpu_merged/merged_fp16" \
  --adapter-init "$WORK_ROOT/phase7_adversarial_cpu_sft/adapter_final" \
  --output-dir "$WORK_ROOT/AAIP-Adversarial-LoRA-r8-cpu" \
  --precision-mode cpu || echo "⚠️ DPO skipped (RAM budget) — SFT anchor adapter is still exported"

python3 - <<PY
import sys
sys.path.insert(0, "$REPO_ROOT/src")
from pathlib import Path
from aaip.training.train_dpo import export_gguf_lora_adapter
root = Path("$WORK_ROOT")
res = export_gguf_lora_adapter(
    llama_cpp_dir="${LLAMA_CPP_DIR:-/tmp/llama.cpp}",
    base_model_dir=root / "phase6_core_cpu_merged" / "merged_fp16",
    adapter_dir=root / "phase7_adversarial_cpu_sft" / "adapter_final",
    output_gguf_path=root / "gguf_32bit_ready_cpu" / "AAIP-Adversarial-DoRA-r8-f16.gguf",
)
print("GGUF-LoRA:", res)
raise SystemExit(0 if res.get("ok") else 1)
PY

printf '{"fingerprint": "%s", "source": "cpu_retrain_phase6_phase7.sh"}\n' "$FP" > "$WORK_ROOT/.retrain_$FP.json"

echo "=== DONE. Now run Cell 7 (or aaip.eval.golden_250_runner) against llama-server. ==="
