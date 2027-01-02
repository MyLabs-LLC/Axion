#!/usr/bin/env bash
set -euo pipefail

# Axino 1M -> 512M Scaling Regression & Layer-Depth Sweep Runner (release/0.0.3)
# Trains each rung on CUDA in OCP MXFP6, auto-exports all 3 inference targets
# (CUDA, Apple Silicon Metal, Intel Linux CPU), scores the quality suite including BLiMP and ARC-Easy,
# and prints the live Pareto scaling table.
#
# Safe to rerun after a crash or Ctrl-C: training passes --resume (continues from the newest
# output/relics/<run>/ckpt-step*.axinock), finished rungs are not retrained, and a rung is benchmarked
# only if its label is not already in the report.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CUDA_DIR}/.." && pwd)"

RUNG="1m"
REGIME="chinchilla"    # smoke (2x) | chinchilla (20x) | overtrain (50x) | supertrain (100x) | all
SWEEP_DEPTH=0
DATA_PATH=""
DTYPE="uint16"
VAL_TOKENS=""
VOCAB_PATH=""
OUT_JSONL="${REPO_ROOT}/output/cuda/reports/scaling_ladder.jsonl"
DRY_RUN=0
ALLOW_SYNTHETIC=0
UV_BIN="${AXION_UV:-$(command -v uv 2>/dev/null || echo "${HOME}/.local/bin/uv")}"
VAL_SEQS="64"
EVAL_SEQ_LEN="512"
GEN_TOKENS="64"
BLIMP_PATH="data/evals/blimp.jsonl"
ARC_EASY_PATH="data/evals/arc_easy.jsonl"
BLIMP_PER_UID="50"

usage() {
    cat <<EOF
Usage: $0 [options]
  --rung RUNG         1m | 2m | 4m | 8m | 16m | 32m | 64m | 128m | 256m | 512m | all (default: 1m)
  --regime MODE       smoke (2x tok/param) | chinchilla (20x) | overtrain (50x) | supertrain (100x) | all (default: chinchilla)
                      all runs chinchilla, overtrain, and supertrain; smoke stays a separate explicit regime
  --sweep-depth       Test 3 depth/width shapes (shallow, balanced, deep) at each rung
  --data PATH         FineWeb-Edu memmap (.bin). Default: per-rung corpus under data/rungs/<regime>/
  --dtype TYPE        uint16 or uint8 (default: uint16)
  --val-tokens N      Held-out validation tail token count (default: 10000000)
  --vocab PATH        SentencePiece .vocab file for the quality suite
                      (default: data/tokenizer/axion4k.vocab)
  --allow-synthetic   Allow synthetic corpus when the FineWeb-Edu memmap is missing
  --out-jsonl PATH    Benchmark JSONL report path (default: output/cuda/reports/scaling_ladder.jsonl)
  --checkpoint-every N  Resumable checkpoint interval in steps (default: 500)
  --dry-run           Print exact training + benchmark commands without executing
  -h, --help          Show this help
EOF
}

CHECKPOINT_EVERY="500"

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
        --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

TRAIN_BIN="${REPO_ROOT}/output/cuda/build/axino-1m"
BENCH_BIN="${REPO_ROOT}/output/cuda/build/axino-bench"

case "${REGIME}" in
    smoke|chinchilla|overtrain|supertrain|all) ;;
    *) echo "Unknown --regime: ${REGIME}" >&2; exit 2 ;;
esac

if [[ "${REGIME}" == "all" ]]; then
    REGIMES=(chinchilla overtrain supertrain)
else
    REGIMES=("${REGIME}")
fi

if [[ -z "${VAL_TOKENS}" ]]; then
    VAL_TOKENS="10000000"
fi
if [[ -z "${VOCAB_PATH}" ]]; then
    VOCAB_PATH="data/tokenizer/axion4k.vocab"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
    # Incremental: rebuilds only when sources changed, so a resumed ladder never runs stale binaries.
    make -C "${CUDA_DIR}" all
fi

cd "${REPO_ROOT}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "Would prepare official BLiMP and ARC-Easy eval sets under data/evals/"
else
    "${UV_BIN}" run --python 3.14 scripts/prepare_eval_sets.py
fi

# Emit "variant d L H ff S mb nm lr min_lr c2_steps c20_steps c50_steps c100_steps" lines for a rung
rung_specs() {
    local r="$1"
    local sweep="$2"
    case "${r}" in
        1m)
            echo "balanced 64 10 2 256 512 64 1 4.0e-3 4.0e-4 63 621 1553 3105"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  96 2  3 384 512 64 1 4.0e-3 4.0e-4 62 616 1539 3077"
                echo "deep     64 12 2 256 512 64 1 4.0e-3 4.0e-4 69 681 1703 3405"
            fi
            ;;
        2m)
            echo "balanced 128 6  4 512 512 64 1 3.0e-3 3.0e-4 137 1362 3403 6806"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  160 3  5 640 512 64 1 3.0e-3 3.0e-4 137 1364 3409 6816"
                echo "deep     96  13 3 384 512 64 1 3.0e-3 3.0e-4 136 1360 3399 6796"
            fi
            ;;
        4m)
            echo "balanced 192 6 6 768 512 64 2 2.4e-3 2.4e-4 130 1291 3227 6454"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  224 4 7 896 512 64 2 2.4e-3 2.4e-4 130 1297 3241 6479"
                echo "deep     160 9 5 640 512 64 2 2.4e-3 2.4e-4 125 1246 3115 6224"
            fi
            ;;
        8m)
            echo "balanced 256 8  8 1024 512 64 2 2.0e-3 2.0e-4 257 2562 6404 12807"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  320 5  5 1280 512 64 2 2.0e-3 2.0e-4 268 2676 6689 13381"
                echo "deep     192 15 6 768  512 64 2 2.0e-3 2.0e-4 251 2506 6265 12535"
            fi
            ;;
        16m)
            echo "balanced 384 7  6 1536 512 64 2 1.5e-3 1.5e-4 475 4742 11855 23709"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  448 5  7 1792 512 64 2 1.5e-3 1.5e-4 480 4798 11995 23983"
                echo "deep     320 11 5 1280 512 64 2 1.5e-3 1.5e-4 493 4928 12320 24637"
            fi
            ;;
        32m)
            echo "balanced 512 9  8  2048 512 64 2 1.2e-3 1.2e-4 993 9923 24808 49615"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  640 5  10 2560 512 64 2 1.2e-3 1.2e-4 911 9104 22759 45511"
                echo "deep     384 16 6  1536 512 64 2 1.2e-3 1.2e-4 961 9604 24010 48020"
            fi
            ;;
        64m)
            echo "balanced 640 12 10 2560 512 64 2 9.0e-4 9.0e-5 1961 19605 49013 98025"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  768 8  12 3072 512 64 2 9.0e-4 9.0e-5 1921 19205 48012 96020"
                echo "deep     512 19 8  2048 512 64 2 9.0e-4 9.0e-5 1953 19526 48814 97631"
            fi
            ;;
        128m)
            echo "balanced 768 17 12 3072 512 32 4 6.0e-4 6.0e-5 3865 38649 96621 193242"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  896 12 14 3584 512 32 4 6.0e-4 6.0e-5 3753 37528 93819 187635"
                echo "deep     640 25 10 2560 512 32 4 6.0e-4 6.0e-5 3911 39111 97778 195550"
            fi
            ;;
        256m)
            echo "balanced 1024 20 16 4096 512 16 8 4.0e-4 4.0e-5 7937 79373 198432 396864"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  1152 15 18 4608 512 16 8 4.0e-4 4.0e-5 7579 75791 189477 378954"
                echo "deep     768 36 12 3072 512 16 8 4.0e-4 4.0e-5 7970 79697 199243 398486"
            fi
            ;;
        512m)
            echo "balanced 1408 21 22 5632 512 8 16 3.0e-4 3.0e-5 15600 155998 389996 779992"
            if [[ "${sweep}" -eq 1 ]]; then
                echo "shallow  1536 18 24 6144 512 8 16 3.0e-4 3.0e-5 15938 159377 398443 796887"
                echo "deep     1024 40 16 4096 512 8 16 3.0e-4 3.0e-5 15619 156185 390463 780927"
            fi
            ;;
        *)
            echo "Unknown rung: ${r}" >&2
            exit 2
            ;;
    esac
}

if [[ "${RUNG}" == "all" ]]; then
    RUNGS=(1m 2m 4m 8m 16m 32m 64m 128m 256m 512m)
else
    # Validate here: rung_specs runs inside a process substitution, where `exit` cannot stop
    # this script.
    case "${RUNG}" in
        1m|2m|4m|8m|16m|32m|64m|128m|256m|512m) RUNGS=("${RUNG}") ;;
        *) echo "Unknown rung: ${RUNG}" >&2; usage; exit 2 ;;
    esac
fi

for REGIME in "${REGIMES[@]}"; do
    if [[ -z "${DATA_PATH}" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            echo "Would prepare per-rung FineWeb-Edu corpora for rung=${RUNG} regime=${REGIME} val_tokens=${VAL_TOKENS}"
        else
            "${UV_BIN}" run --python 3.14 scripts/prepare_rung_corpora.py \
                --regime "${REGIME}" \
                --rung "${RUNG}" \
                --val-tokens "${VAL_TOKENS}"
        fi
        if [[ ! -f "${VOCAB_PATH}" && "${DRY_RUN}" -eq 0 ]]; then
            echo "missing vocab: ${VOCAB_PATH}" >&2
            exit 1
        fi
    fi

    for r in "${RUNGS[@]}"; do
        while read -r variant d L H ff S mb nm lr min_lr c2_steps c20_steps c50_steps c100_steps; do
            [[ -z "${variant}" ]] && continue

            case "${REGIME}" in
                smoke)      steps="${c2_steps}" ;;
                chinchilla) steps="${c20_steps}" ;;
                overtrain)  steps="${c50_steps}" ;;
                supertrain) steps="${c100_steps}" ;;
                *) echo "Unknown --regime: ${REGIME}" >&2; exit 2 ;;
            esac

            warmup=$(( steps / 10 ))
            (( warmup < 2 )) && warmup=2
            (( warmup > 1500 )) && warmup=1500
            eval_every=$(( steps / 5 ))
            (( eval_every < 1 )) && eval_every=1

            run_name="axino-${r}-${variant}-${REGIME}"
            trained_tokens=$(( steps * mb * nm * S ))
            rung_data="${DATA_PATH}"
            rung_val="${VAL_TOKENS}"
            if [[ -z "${rung_data}" ]]; then
                rung_data="data/rungs/${REGIME}/${r}.bin"
            fi

            train_cmd=(
                "${TRAIN_BIN}"
                --precision fp6
                --vocab-size 4096
                --d-model "${d}" --n-layers "${L}" --n-heads "${H}" --d-ff "${ff}" --seq-len "${S}"
                --micro-batch "${mb}" --n-microbatches "${nm}"
                --steps "${steps}" --lr "${lr}" --min-lr "${min_lr}" --warmup-steps "${warmup}"
                --eval-every "${eval_every}" --sample-tokens 0
                --dtype "${DTYPE}" --val-tokens "${rung_val}"
                --checkpoint-every "${CHECKPOINT_EVERY}" --resume
                --run-name "${run_name}"
            )
            if [[ -n "${rung_data}" ]]; then
                train_cmd+=(--data "${rung_data}")
            fi
            if [[ "${ALLOW_SYNTHETIC}" -eq 1 ]]; then
                train_cmd+=(--allow-synthetic)
            fi

            intel_relic="output/relics/${run_name}/targets/intel-cpu/${run_name}-intel-cpu.axino"
            bench_cmd=(
                "${BENCH_BIN}"
                --relic "${intel_relic}"
                --label "${run_name}"
                --trained-tokens "${trained_tokens}"
                --val-seqs "${VAL_SEQS}"
                --eval-seq-len "${EVAL_SEQ_LEN}"
                --gen-tokens "${GEN_TOKENS}"
                --cuda-batch 128
                --blimp "${BLIMP_PATH}"
                --blimp-per-uid "${BLIMP_PER_UID}"
                --arc-easy "${ARC_EASY_PATH}"
                --out-jsonl "${OUT_JSONL}"
            )
            if [[ -n "${rung_data}" ]]; then
                bench_cmd+=(--data "${rung_data}" --dtype "${DTYPE}" --val-tokens "${rung_val}")
            fi
            if [[ -n "${VOCAB_PATH}" ]]; then
                bench_cmd+=(--vocab "${VOCAB_PATH}")
            fi

            echo ">>> [${run_name}] d=${d} L=${L} H=${H} ff=${ff} S=${S} steps=${steps} tokens=${trained_tokens} data=${rung_data:-synthetic} val_tokens=${rung_val}"
            if [[ "${DRY_RUN}" -eq 1 ]]; then
                printf '  TRAIN: %q' "${train_cmd[0]}"; printf ' %q' "${train_cmd[@]:1}"; echo
                printf '  BENCH: %q' "${bench_cmd[0]}"; printf ' %q' "${bench_cmd[@]:1}"; echo
            else
                if [[ -n "${rung_data}" && ! -f "${rung_data}" ]]; then
                    echo "missing corpus: ${rung_data}" >&2
                    exit 1
                fi
                if [[ -f "${intel_relic}" && ( -z "${rung_data}" || "${intel_relic}" -nt "${rung_data}" ) ]]; then
                    echo "    trained already (${intel_relic}); skipping training"
                else
                    "${train_cmd[@]}"
                fi
                quality_row=""
                if [[ -f "${OUT_JSONL}" ]]; then
                    quality_row="$(grep -F "\"label\": \"${run_name}\"" "${OUT_JSONL}" | tail -n 1 || true)"
                fi
                if [[ -n "${quality_row}" && "${quality_row}" != *'"val_ce": 0.0000'* && "${quality_row}" == *'"probe_acc_pct"'* && "${quality_row}" == *'"val_bpb"'* && "${quality_row}" == *'"gen_distinct2"'* && "${quality_row}" == *'"blimp_acc_pct"'* && "${quality_row}" == *'"arc_easy_acc_pct"'* ]]; then
                    echo "    quality benchmark row already in ${OUT_JSONL}; skipping benchmark"
                else
                    if [[ -n "${quality_row}" ]]; then
                        echo "    replacing incomplete benchmark row for ${run_name}"
                        grep -vF "\"label\": \"${run_name}\"" "${OUT_JSONL}" > "${OUT_JSONL}.tmp" || true
                        mv "${OUT_JSONL}.tmp" "${OUT_JSONL}"
                    fi
                    "${bench_cmd[@]}"
                fi
            fi
        done < <(rung_specs "${r}" "${SWEEP_DEPTH}")
    done
done

if [[ "${DRY_RUN}" -eq 0 && -f "${OUT_JSONL}" ]]; then
    echo ""
    echo "=== Full BLiMP re-score for Pareto winners ==="
    winners="$("${UV_BIN}" run --python 3.14 - "${OUT_JSONL}" <<'PY'
import json, sys
from collections import defaultdict
rows = []
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        if line.startswith("{"):
            rows.append(json.loads(line))
by_rung = defaultdict(list)
for row in rows:
    parts = str(row.get("label", "")).split("-")
    if len(parts) >= 4:
        by_rung[parts[1]].append(row)
winners = []
for group in by_rung.values():
    winners.append(max(group, key=lambda r: float(r.get("quality_score", 0.0)))["label"])
    winners.append(max(group, key=lambda r: float(r.get("cpu_pareto_score", 0.0)))["label"])
for label in sorted(set(winners)):
    print(label)
PY
)"
    while IFS= read -r label; do
        [[ -z "${label}" ]] && continue
        quality_row="$(grep -F "\"label\": \"${label}\"" "${OUT_JSONL}" | tail -n 1 || true)"
        if [[ "${quality_row}" == *'"blimp_full": true'* ]]; then
            echo "    ${label} already has full BLiMP"
            continue
        fi
        intel_relic="output/relics/${label}/targets/intel-cpu/${label}-intel-cpu.axino"
        if [[ ! -f "${intel_relic}" ]]; then
            echo "    missing relic for winner ${label}; skipping full BLiMP" >&2
            continue
        fi
        echo "    full BLiMP for winner ${label}"
        grep -vF "\"label\": \"${label}\"" "${OUT_JSONL}" > "${OUT_JSONL}.tmp" || true
        mv "${OUT_JSONL}.tmp" "${OUT_JSONL}"
        winner_cmd=(
            "${BENCH_BIN}"
            --relic "${intel_relic}"
            --label "${label}"
            --val-seqs "${VAL_SEQS}"
            --eval-seq-len "${EVAL_SEQ_LEN}"
            --gen-tokens "${GEN_TOKENS}"
            --cuda-batch 128
            --blimp "${BLIMP_PATH}"
            --blimp-per-uid 0
            --arc-easy "${ARC_EASY_PATH}"
            --out-jsonl "${OUT_JSONL}"
        )
        # Recover corpus flags from the rung name when the default layout is used.
        rung="${label#axino-}"
        rung="${rung%%-*}"
        regime="${label##*-}"
        if [[ -f "data/rungs/${regime}/${rung}.bin" ]]; then
            winner_cmd+=(--data "data/rungs/${regime}/${rung}.bin" --dtype "${DTYPE}" --val-tokens "${VAL_TOKENS}")
        fi
        if [[ -n "${VOCAB_PATH}" ]]; then
            winner_cmd+=(--vocab "${VOCAB_PATH}")
        fi
        "${winner_cmd[@]}"
    done <<< "${winners}"

    echo ""
    echo "=== Axino Scaling Regression Summary (${OUT_JSONL}) ==="
    "${BENCH_BIN}" --show-table "${OUT_JSONL}"
fi
