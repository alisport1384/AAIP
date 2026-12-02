#!/usr/bin/env bash
# AAIP v2.0.0 — 32-Bit & 64-Bit Portable Local Launcher (RAM < 750 MB!)
# Starts:
#   1. Optional llama-server for AAIP-Epistemic-Core GGUF Q4_K_M (~390 MB) on :8081
#   2. Optional llama-server with unmerged Adversarial-DoRA GGUF LoRA (~4 MB) on :8082
#   3. AAIP v2.0.0 FastAPI + Persian RTL Web UI + 32-bit SQLite3 FTS5+f16 Vault on :7860
#
# Usage:
#   ./scripts/run_32bit_local.sh
#   CORE_GGUF=./models/aaip-epistemic-core-0.5b-q4_k_m.gguf \
#   ADV_LORA_GGUF=./models/AAIP-Adversarial-DoRA-r8-f16.gguf \
#   ./scripts/run_32bit_local.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PORT="${PORT:-7860}"
CORE_PORT="${CORE_PORT:-8081}"
ADV_PORT="${ADV_PORT:-8082}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
CORE_GGUF="${CORE_GGUF:-}"
ADV_LORA_GGUF="${ADV_LORA_GGUF:-}"
CTX_SIZE="${CTX_SIZE:-4096}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 2)}"

export PYTHONPATH="${REPO_ROOT}/src"
export AAIP_DATA_DIR="${AAIP_DATA_DIR:-${REPO_ROOT}/.aaip_local_data}"
export AAIP_DISCOVERY_DRY_RUN="${AAIP_DISCOVERY_DRY_RUN:-true}"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

if [[ -n "${CORE_GGUF}" && -f "${CORE_GGUF}" ]] && command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
  echo "[AAIP 32-Bit] Starting Epistemic Core GGUF server on 127.0.0.1:${CORE_PORT}..."
  "${LLAMA_SERVER_BIN}" \
    -m "${CORE_GGUF}" \
    --host 127.0.0.1 --port "${CORE_PORT}" \
    -c "${CTX_SIZE}" -t "${THREADS}" --jinja &
  PIDS+=("$!")
  export AAIP_LLM_BASE_URL="http://127.0.0.1:${CORE_PORT}"
  export AAIP_CORE_MODEL="aaip-epistemic-core"

  if [[ -n "${ADV_LORA_GGUF}" && -f "${ADV_LORA_GGUF}" ]]; then
    echo "[AAIP 32-Bit] Starting Adversarial-DoRA GGUF LoRA server on 127.0.0.1:${ADV_PORT}..."
    "${LLAMA_SERVER_BIN}" \
      -m "${CORE_GGUF}" \
      --lora "${ADV_LORA_GGUF}" \
      --host 127.0.0.1 --port "${ADV_PORT}" \
      -c "${CTX_SIZE}" -t "${THREADS}" --jinja &
    PIDS+=("$!")
    export AAIP_ADVERSARIAL_LLM_BASE_URL="http://127.0.0.1:${ADV_PORT}"
    export AAIP_ADVERSARIAL_MODEL="aaip-adversarial-dora"
  fi
  sleep 2
else
  echo "[AAIP 32-Bit] No CORE_GGUF / llama-server configured — running in offline deterministic fallback mode."
fi

echo "[AAIP 32-Bit] Launching AAIP v2.0.0 Web UI on http://0.0.0.0:${PORT} (dry_run=${AAIP_DISCOVERY_DRY_RUN})..."
exec python3 -m uvicorn aaip.app.server:app --host 0.0.0.0 --port "${PORT}"
