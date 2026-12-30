#!/usr/bin/env bash
set -euo pipefail

# End-to-end tmux launcher for Axino 1M -> 128M FineWeb-Edu scaling regression (release/0.0.2).
# Idempotently prepares the 4K SentencePiece tokenizer and FineWeb-Edu uint16 corpus
# (with automatic --resume if a progress manifest exists), then runs run_scaling_ladder.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CUDA_DIR}/.." && pwd)"

SESSION="axino-ladder"
RUNG="all"
REGIME="chinchilla"    # chinchilla (20x, 2.6B corpus) | overtrain (50x, 6.5B corpus)
SWEEP_DEPTH=0
ATTACH=0
NO_TMUX=0
VAL_TOKENS=10000000
TRAIN_TOKENS=""
DATA_PATH=""
META_PATH=""
UV_BIN="${AXION_UV:-$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")}"

usage() {
    cat <<EOF
Usage: $0 [options]
  --session NAME      tmux session name (default: axino-ladder)
  --rung RUNG         1m|2m|4m|8m|16m|32m|64m|128m|all (default: all)
  --regime MODE       chinchilla (20x, 2.6B corpus) | overtrain (50x, 6.5B corpus) (default: chinchilla)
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

if [[ -z "${TRAIN_TOKENS}" ]]; then
    if [[ "${REGIME}" == "overtrain" ]]; then
        TRAIN_TOKENS=6500000000
    else
        TRAIN_TOKENS=2600000000
    fi
fi

TOTAL_TOKENS=$(( TRAIN_TOKENS + VAL_TOKENS ))

if [[ -z "${DATA_PATH}" ]]; then
    if [[ "${REGIME}" == "overtrain" ]]; then
        DATA_PATH="data/fineweb_edu_6.5B_axion4k.bin"
        META_PATH="data/meta_6.5b_axion4k.json"
    else
        DATA_PATH="data/fineweb_edu_2.6B_axion4k.bin"
        META_PATH="data/meta_2.6b_axion4k.json"
    fi
elif [[ -z "${META_PATH}" ]]; then
    META_PATH="${DATA_PATH%.bin}.meta.json"
fi

TOKENIZER_MODEL="data/tokenizer/axion4k.model"
TOKENIZER_VOCAB="data/tokenizer/axion4k.vocab"
REPORT_DIR="${CUDA_DIR}/reports"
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
        "${UV_BIN}" run scripts/train_tokenizer.py \
            --out-dir data/tokenizer \
            --prefix axion4k \
            --vocab-size 4096
    fi

    echo "=== [3/4] Preparing FineWeb-Edu corpus (${DATA_PATH}, total=${TOTAL_TOKENS}) ==="
    local expected_bytes=$(( TOTAL_TOKENS * 2 ))
    local actual_bytes=0
    if [[ -f "${DATA_PATH}" ]]; then
        actual_bytes="$(stat -c%s "${DATA_PATH}")"
    fi

    if [[ -f "${DATA_PATH}" && -f "${META_PATH}" && "${actual_bytes}" -eq "${expected_bytes}" ]]; then
        echo "Corpus already complete and verified: ${DATA_PATH} (${actual_bytes} bytes)"
    else
        local prep_cmd=(
            "${UV_BIN}" run scripts/prepare_data.py
            --tokens "${TOTAL_TOKENS}"
            --train-tokens "${TRAIN_TOKENS}"
            --val-tokens "${VAL_TOKENS}"
            --dataset-prefix sample/10BT/
            --out "${DATA_PATH}"
            --tokenizer "${TOKENIZER_MODEL}"
            --meta "${META_PATH}"
        )
        if [[ -f "${DATA_PATH}.progress.json" ]]; then
            echo "Found interrupted progress manifest (${DATA_PATH}.progress.json); resuming..."
            prep_cmd+=(--resume)
        fi
        "${prep_cmd[@]}"
    fi

    echo "=== [4/4] Running Axino scaling regression (rung=${RUNG}, regime=${REGIME}, sweep_depth=${SWEEP_DEPTH}) ==="
    local ladder_cmd=(
        "${SCRIPT_DIR}/run_scaling_ladder.sh"
        --rung "${RUNG}"
        --regime "${REGIME}"
        --data "${DATA_PATH}"
        --val-tokens "${VAL_TOKENS}"
        --vocab "${TOKENIZER_VOCAB}"
        --out-jsonl "${OUT_JSONL}"
    )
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
    --train-tokens "${TRAIN_TOKENS}"
    --val-tokens "${VAL_TOKENS}"
    --data "${DATA_PATH}"
    --meta "${META_PATH}"
)
if [[ "${SWEEP_DEPTH}" -eq 1 ]]; then
    INNER_ARGS+=(--sweep-depth)
fi

CMD_STR="$(printf '%q ' "${SELF_ABS}" "${INNER_ARGS[@]}")"
tmux new-session -d -s "${SESSION}" -c "${REPO_ROOT}" "bash -lc '${CMD_STR}; echo; echo \"[Session finished — press enter to exit]\"; read -r'"

echo "Launched tmux session '${SESSION}'."
echo "  Attach : tmux attach -t ${SESSION}"
echo "  Logs   : tail -f ${LOG_FILE}"
echo "  Table  : ./cuda/build/axino-bench --show-table ${OUT_JSONL}"

if [[ "${ATTACH}" -eq 1 ]]; then
    exec tmux attach -t "${SESSION}"
fi
