#!/usr/bin/env bash
set -euo pipefail

# Axino 1M -> 128M Scaling Regression & Layer-Depth Sweep Runner (release/0.0.2)
# Trains each rung on CUDA in OCP MXFP6, auto-exports all 3 inference targets
# (CUDA, Apple Silicon Metal, Intel Linux CPU), benchmarks on Axino Standard Candles,
# and prints the live Pareto scaling table.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CUDA_DIR}/.." && pwd)"

RUNG="1m"
REGIME="chinchilla"    # chinchilla (20x) | overtrain (50x) | smoke (fast verification)
SWEEP_DEPTH=0
DATA_PATH=""
DTYPE="uint16"
VAL_TOKENS="0"
VOCAB_PATH=""
OUT_JSONL="${CUDA_DIR}/reports/scaling_ladder.jsonl"
DRY_RUN=0
ALLOW_SYNTHETIC=0

usage() {
    cat <<EOF
Usage: $0 [options]
  --rung RUNG         1m | 2m | 4m | 8m | 16m | 32m | 64m | 128m | all (default: 1m)
  --regime MODE       chinchilla (20x tok/param) | overtrain (50x) | smoke (default: chinchilla)
  --sweep-depth       Test 3 depth/width shapes (shallow, balanced, deep) at each rung
  --data PATH         FineWeb-Edu memmap (.bin)
  --dtype TYPE        uint16 or uint8 (default: uint16)
  --val-tokens N      Held-out validation tail token count (default: 0)
  --vocab PATH        SentencePiece .vocab file for 32-item Standard Candles scoring
  --allow-synthetic   Allow synthetic corpus (for --regime smoke without FineWeb-Edu on disk)
  --out-jsonl PATH    Benchmark JSONL report path (default: cuda/reports/scaling_ladder.jsonl)
  --dry-run           Print exact training + benchmark commands without executing
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rung) RUNG="$2"; shift 2 ;;
        --regime) REGIME="$2"; shift 2 ;;
        --sweep-depth) SWEEP_DEPTH=1; shift ;;
        --data) DATA_PATH="$2"; shift 2 ;;
        --dtype) DTYPE="$2"; shift 2 ;;
        --val-tokens) VAL_TOKENS="$2"; shift 2 ;;
        --vocab) VOCAB_PATH="$2"; shift 2 ;;
        --allow-synthetic) ALLOW_SYNTHETIC=1; shift ;;
        --out-jsonl) OUT_JSONL="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

TRAIN_BIN="${CUDA_DIR}/build/axino-1m"
BENCH_BIN="${CUDA_DIR}/build/axino-bench"

if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ ! -x "${TRAIN_BIN}" || ! -x "${BENCH_BIN}" ]]; then
        make -C "${CUDA_DIR}" all
    fi
fi

# Emit "variant d L H ff S mb nm lr min_lr c20_steps c50_steps" lines for a rung
rung_specs() {
    local r="$1"
    local sweep="$2"
    case "${r}" in
        1m)
            echo "balanced 64 10 2 256 512 8 8 4.0e-3 4.0e-4 621 1553"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  96 2  3 384 512 8 8 4.0e-3 4.0e-4 616 1539"
                echo "deep     64 12 2 256 512 8 8 4.0e-3 4.0e-4 681 1703"
            fi
            ;;
        2m)
            echo "balanced 128 6  4 512 512 8 8 3.0e-3 3.0e-4 1362 3403"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  160 3  5 640 512 8 8 3.0e-3 3.0e-4 1364 3409"
                echo "deep     96  13 3 384 512 8 8 3.0e-3 3.0e-4 1360 3399"
            fi
            ;;
        4m)
            echo "balanced 192 6 6 768 512 8 16 2.4e-3 2.4e-4 1291 3227"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  224 4 7 896 512 8 16 2.4e-3 2.4e-4 1297 3241"
                echo "deep     160 9 5 640 512 8 16 2.4e-3 2.4e-4 1246 3115"
            fi
            ;;
        8m)
            echo "balanced 256 8  8 1024 512 8 16 2.0e-3 2.0e-4 2562 6404"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  320 5  5 1280 512 8 16 2.0e-3 2.0e-4 2676 6689"
                echo "deep     192 15 6 768  512 8 16 2.0e-3 2.0e-4 2506 6265"
            fi
            ;;
        16m)
            echo "balanced 384 7  6 1536 512 8 16 1.5e-3 1.5e-4 4742 11855"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  448 5  7 1792 512 8 16 1.5e-3 1.5e-4 4798 11995"
                echo "deep     320 11 5 1280 512 8 16 1.5e-3 1.5e-4 4928 12320"
            fi
            ;;
        32m)
            echo "balanced 512 9  8  2048 512 4 32 1.2e-3 1.2e-4 9923 24808"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  640 5  10 2560 512 4 32 1.2e-3 1.2e-4 9104 22759"
                echo "deep     384 16 6  1536 512 4 32 1.2e-3 1.2e-4 9604 24010"
            fi
            ;;
        64m)
            echo "balanced 640 12 10 2560 512 4 32 9.0e-4 9.0e-5 19605 49013"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  768 8  12 3072 512 4 32 9.0e-4 9.0e-5 19205 48012"
                echo "deep     512 19 8  2048 512 4 32 9.0e-4 9.0e-5 19526 48814"
            fi
            ;;
        128m)
            echo "balanced 768 17 12 3072 512 2 64 6.0e-4 6.0e-5 38649 96621"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  896 12 14 3584 512 2 64 6.0e-4 6.0e-5 37528 93819"
                echo "deep     640 25 10 2560 512 2 64 6.0e-4 6.0e-5 39111 97778"
            fi
            ;;
        *)
            echo "Unknown rung: ${r}" >&2
            exit 2
            ;;
    esac
}

if [[ "${RUNG}" == "all" ]]; then
    RUNGS=(1m 2m 4m 8m 16m 32m 64m 128m)
else
    RUNGS=("${RUNG}")
fi

cd "${REPO_ROOT}"

for r in "${RUNGS[@]}"; do
    while read -r variant d L H ff S mb nm lr min_lr c20_steps c50_steps; do
        [[ -z "${variant}" ]] && continue

        case "${REGIME}" in
            chinchilla) steps="${c20_steps}" ;;
            overtrain)  steps="${c50_steps}" ;;
            smoke)
                steps="8"
                S="128"
                mb="2"
                nm="2"
                ;;
            *) echo "Unknown --regime: ${REGIME}" >&2; exit 2 ;;
        esac

        warmup=$(( steps / 10 ))
        (( warmup < 2 )) && warmup=2
        (( warmup > 1500 )) && warmup=1500
        eval_every=$(( steps / 5 ))
        (( eval_every < 1 )) && eval_every=1

        run_name="axino-${r}-${variant}-${REGIME}"
        trained_tokens=$(( steps * mb * nm * S ))

        train_cmd=(
            "${TRAIN_BIN}"
            --precision fp6
            --vocab-size 4096
            --d-model "${d}" --n-layers "${L}" --n-heads "${H}" --d-ff "${ff}" --seq-len "${S}"
            --micro-batch "${mb}" --n-microbatches "${nm}"
            --steps "${steps}" --lr "${lr}" --min-lr "${min_lr}" --warmup-steps "${warmup}"
            --eval-every "${eval_every}" --sample-tokens 0
            --dtype "${DTYPE}" --val-tokens "${VAL_TOKENS}"
            --run-name "${run_name}"
        )
        if [[ -n "${DATA_PATH}" ]]; then
            train_cmd+=(--data "${DATA_PATH}")
        fi
        if [[ "${ALLOW_SYNTHETIC}" -eq 1 ]]; then
            train_cmd+=(--allow-synthetic)
        fi

        intel_relic="relics/${run_name}/targets/intel-cpu/${run_name}-intel-cpu.axino"
        bench_cmd=(
            "${BENCH_BIN}"
            --relic "${intel_relic}"
            --label "${run_name}"
            --trained-tokens "${trained_tokens}"
            --out-jsonl "${OUT_JSONL}"
        )
        if [[ -n "${DATA_PATH}" ]]; then
            bench_cmd+=(--data "${DATA_PATH}" --dtype "${DTYPE}" --val-tokens "${VAL_TOKENS}")
        fi
        if [[ -n "${VOCAB_PATH}" ]]; then
            bench_cmd+=(--vocab "${VOCAB_PATH}")
        fi

        echo ">>> [${run_name}] d=${d} L=${L} H=${H} ff=${ff} S=${S} steps=${steps} tokens=${trained_tokens}"
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            printf '  TRAIN: %q' "${train_cmd[0]}"; printf ' %q' "${train_cmd[@]:1}"; echo
            printf '  BENCH: %q' "${bench_cmd[0]}"; printf ' %q' "${bench_cmd[@]:1}"; echo
        else
            "${train_cmd[@]}"
            "${bench_cmd[@]}"
        fi
    done < <(rung_specs "${r}" "${SWEEP_DEPTH}")
done

if [[ "${DRY_RUN}" -eq 0 && -f "${OUT_JSONL}" ]]; then
    echo ""
    echo "=== Axino Scaling Regression Summary (${OUT_JSONL}) ==="
    "${BENCH_BIN}" --show-table "${OUT_JSONL}"
fi
