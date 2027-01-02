#!/usr/bin/env bash
set -euo pipefail

# End-to-end tmux launcher for Axino 1M -> 512M FineWeb-Edu scaling regression (release/0.0.3).
# Idempotently prepares the 4K SentencePiece tokenizer and FineWeb-Edu uint16 corpus
# (with automatic --resume if a progress manifest exists), then runs run_scaling_ladder.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CUDA_DIR}/.." && pwd)"

SESSION="axino-ladder"
RUNG="all"
REGIME="chinchilla"    # smoke (2x) | chinchilla (20x) | overtrain (50x) | supertrain (100x) | all
SWEEP_DEPTH=0
ATTACH=0
NO_TMUX=0
VAL_TOKENS=10000000
TRAIN_TOKENS=""
DATA_PATH=""
META_PATH=""
UV_BIN="${AXION_UV:-$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")}"

if [[ -f "${REPO_ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.env"
    set +a
fi

usage() {
    cat <<EOF
Usage: $0 [options]
  --session NAME      tmux session name (default: axino-ladder)
  --rung RUNG         1m|2m|4m|8m|16m|32m|64m|128m|256m|512m|all (default: all)
  --regime MODE       smoke (2x) | chinchilla (20x) | overtrain (50x) | supertrain (100x) | all (default: chinchilla)
                      all runs chinchilla, overtrain, and supertrain; smoke stays a separate explicit regime
  --sweep-depth       Also sweep shallow/balanced/deep layer configs at each rung
  --train-tokens N    Override FineWeb-Edu train token count
  --val-tokens N      Held-out tail validation tokens (default: 10000000)
  --data PATH         Override corpus .bin path
  --attach            Attach to the tmux session immediately after launch
  --no-tmux           Run directly in the current shell (no tmux wrapper)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --session) SESSION="$2"; shift 2 ;;
        --rung) RUNG="$2"; shift 2 ;;
        --regime) REGIME="$2"; shift 2 ;;
        --sweep-depth) SWEEP_DEPTH=1; shift ;;
        --train-tokens) TRAIN_TOKENS="$2"; shift 2 ;;
        --val-tokens) VAL_TOKENS="$2"; shift 2 ;;
        --data) DATA_PATH="$2"; shift 2 ;;
        --meta) META_PATH="$2"; shift 2 ;;
        --attach) ATTACH=1; shift ;;
        --no-tmux) NO_TMUX=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

case "${REGIME}" in
    smoke|chinchilla|overtrain|supertrain|all) ;;
    *) echo "Unknown --regime: ${REGIME}" >&2; usage; exit 2 ;;
esac

if [[ -z "${TRAIN_TOKENS}" ]]; then
    TRAIN_TOKENS=0
fi

if [[ -n "${DATA_PATH}" && -z "${META_PATH}" ]]; then
    META_PATH="${DATA_PATH%.bin}.meta.json"
fi

TOKENIZER_MODEL="data/tokenizer/axion4k.model"
TOKENIZER_VOCAB="data/tokenizer/axion4k.vocab"
REPORT_DIR="${REPO_ROOT}/output/cuda/reports"
OUT_JSONL="${REPORT_DIR}/scaling_ladder.jsonl"
LOG_FILE="${REPORT_DIR}/${SESSION}.log"

run_pipeline() {
    cd "${REPO_ROOT}"
    mkdir -p "${REPORT_DIR}"

    echo "=== [1/4] Building Axino CUDA + CPU + Benchmark binaries ==="
    make -C cuda all

    echo "=== [2/4] Preparing 4K FineWeb-Edu SentencePiece tokenizer ==="
    if [[ -f "${TOKENIZER_MODEL}" && -f "${TOKENIZER_VOCAB}" ]]; then
        echo "Tokenizer already exists: ${TOKENIZER_MODEL}"
    else
        "${UV_BIN}" run --python 3.14 scripts/train_tokenizer.py \
            --out-dir data/tokenizer \
            --prefix axion4k \
            --vocab-size 4096
    fi

    echo "=== [3/4] Preparing per-rung FineWeb-Edu corpora (regime=${REGIME}, rung=${RUNG}, val=${VAL_TOKENS}) ==="
    if [[ -n "${DATA_PATH}" ]]; then
        echo "Using explicit corpus override: ${DATA_PATH}"
    else
        "${UV_BIN}" run --python 3.14 scripts/prepare_rung_corpora.py \
            --regime "${REGIME}" \
            --rung "${RUNG}" \
            --val-tokens "${VAL_TOKENS}"
    fi

    echo "=== [4/4] Running Axino scaling regression (rung=${RUNG}, regime=${REGIME}, sweep_depth=${SWEEP_DEPTH}) ==="
    local ladder_cmd=(
        "${SCRIPT_DIR}/run_scaling_ladder.sh"
        --rung "${RUNG}"
        --regime "${REGIME}"
        --val-tokens "${VAL_TOKENS}"
        --vocab "${TOKENIZER_VOCAB}"
        --out-jsonl "${OUT_JSONL}"
    )
    if [[ -n "${DATA_PATH}" ]]; then
        ladder_cmd+=(--data "${DATA_PATH}")
    fi
    if [[ "${SWEEP_DEPTH}" -eq 1 ]]; then
        ladder_cmd+=(--sweep-depth)
    fi
    "${ladder_cmd[@]}"

    echo "=== Completed! Full log: ${LOG_FILE} | Table: ${OUT_JSONL} ==="
}

if [[ "${NO_TMUX}" -eq 1 ]]; then
    mkdir -p "${REPORT_DIR}"
    run_pipeline 2>&1 | tee -a "${LOG_FILE}"
    exit 0
fi

if ! command -v tmux >/dev/null 2>&1; then
    echo "Error: tmux is not installed. Install tmux or rerun with --no-tmux." >&2
    exit 1
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "tmux session '${SESSION}' is already running."
    echo "Attach with: tmux attach -t ${SESSION}"
    if [[ "${ATTACH}" -eq 1 ]]; then
        exec tmux attach -t "${SESSION}"
    fi
    exit 0
fi

# Re-invoke this script inside a detached tmux session with --no-tmux.
SELF_ABS="${SCRIPT_DIR}/$(basename "$0")"
INNER_ARGS=(
    --no-tmux
    --session "${SESSION}"
    --rung "${RUNG}"
    --regime "${REGIME}"
    --val-tokens "${VAL_TOKENS}"
)
if [[ -n "${DATA_PATH}" ]]; then
    INNER_ARGS+=(--data "${DATA_PATH}")
fi
if [[ -n "${META_PATH}" ]]; then
    INNER_ARGS+=(--meta "${META_PATH}")
fi
if [[ "${SWEEP_DEPTH}" -eq 1 ]]; then
    INNER_ARGS+=(--sweep-depth)
fi

CMD_STR="$(printf '%q ' "${SELF_ABS}" "${INNER_ARGS[@]}")"
tmux new-session -d -s "${SESSION}" -c "${REPO_ROOT}" "bash -lc '${CMD_STR}; echo; echo \"[Session finished — press enter to exit]\"; read -r'"

echo "Launched tmux session '${SESSION}'."
echo "  Attach : tmux attach -t ${SESSION}"
echo "  Logs   : tail -f ${LOG_FILE}"
echo "  Table  : ./output/cuda/build/axino-bench --show-table ${OUT_JSONL}"

if [[ "${ATTACH}" -eq 1 ]]; then
    exec tmux attach -t "${SESSION}"
fi
