# Axino Scaling Ladder & CPU Model Regression (`release/0.0.2`)

> **Goal:** Systematically scale **Axino** across `1M → 2M → 4M → 8M → 16M → 32M → 64M → 128M → 256M → 512M` parameters on **FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)** in **OCP MXFP6**, empirically tuning layer depth and token budget with a fixed benchmark (**Axino Standard Candles**) to build the strongest small model that runs blazingly fast on a CPU-only machine.

---

## 1. Prepare FineWeb-Edu Data (Per-Rung Train Prefix + Shared Held-Out Tail)

Using one consistent `4,096`-token SentencePiece vocabulary (`data/tokenizer/axion4k.{model,vocab}`) across all 10 rungs guarantees that **FineWeb-Edu validation cross-entropy (`val_ce`)**, **perplexity (`val_ppl`)**, **bits-per-byte (`val_bpb`)**, **BLiMP**, and **ARC-Easy** scores are **100% apples-to-apples comparable** from `1M` to `512M`.

Each rung gets its own corpus:

- Train split = that rung's Smoke `2×`, Chinchilla `20×`, Overtrain `50×`, or Supertrain `100×` token budget
- Validation split = the same **10M-token held-out tail** for every rung in the regime

`scripts/prepare_rung_corpora.py` builds one master FineWeb-Edu stream from `sample/100BT`, then slices `data/rungs/<regime>/<rung>.bin`. `sample/100BT` is required because 512M Supertrain needs `52.2B` axion4k tokens, which does not fit in `sample/10BT`. `run_scaling_ladder.sh` does this automatically when `--data` is omitted, then trains and scores that rung on its corpus.

```bash
# Prepare every Chinchilla rung corpus (1M through 512M) with a shared 10M val tail
uv run --python 3.14 scripts/prepare_rung_corpora.py --regime chinchilla --rung all

# Prepare every regime (smoke 2x, chinchilla 20x, overtrain 50x, supertrain 100x):
uv run --python 3.14 scripts/prepare_rung_corpora.py --regime all --rung all

# Or prepare one rung:
uv run --python 3.14 scripts/prepare_rung_corpora.py --regime chinchilla --rung 64m
```

---

## 2. Exact `1M → 512M` Scaling Regression Ladder

All shapes keep `d_model` and `d_ff` multiples of `32` (for OCP MXFP6 block-32 and Intel AVX2+FMA3 SIMD alignment) and even `head_dim` (`32` or `64`) for interleaved RoPE. Every rung trains in `--precision fp6` on a single 24 GB RTX 3090 and automatically exports all **3 inference targets** (`cuda`, `apple-gpu`, `intel-cpu`).

### Token Budget Regimes
- **Smoke (`2 × N` tokens):** Short FineWeb-Edu pass that still scales with model size, used to verify the full train → export → bench path before a long run.
- **Chinchilla Optimal (`20 × N` tokens):** Fastest compute-optimal scaling regression to map the loss curve across all 10 rungs.
- **CPU Inference-Optimal Overtrain (`50 × N` tokens):** Small CPU models are deployed billions of times after training; overtraining `2.5×` past Chinchilla dramatically improves small-model quality at **zero extra CPU inference latency**.
- **Supertrain (`100 × N` tokens):** `5×` Chinchilla token budget for the strongest small-model quality at the same CPU inference cost.
- **`--regime all`:** Runs chinchilla, then overtrain, then supertrain. Smoke stays a separate explicit regime.

| Rung | Exact Params | Shape (`d / L / H / d_ff`) | `MXFP6` Size | Batch (`mb×nm×S` = tok/step) | Peak LR → Min LR | Smoke `2×` Tokens (Steps) | Chinchilla `20×` Tokens (Steps) | Overtrain `50×` Tokens (Steps) | Supertrain `100×` Tokens (Steps) |
|---|---:|---|---:|---|---|---:|---:|---:|---:|
| **`1m`** | `1,017,152` | `64 / 10 / 2 / 256` | `0.76 MiB` | `64×1×512` = `32,768` | `4.0e-3 → 4.0e-4` | `2.1M` (`63` steps) | `20.3M` (`621` steps) | `50.9M` (`1,553` steps) | `101.7M` (`3,105` steps) |
| **`2m`** | `2,229,888` | `128 / 6 / 4 / 512` | `1.66 MiB` | `64×1×512` = `32,768` | `3.0e-3 → 3.0e-4` | `4.5M` (`137` steps) | `44.6M` (`1,362` steps) | `111.5M` (`3,403` steps) | `223.0M` (`6,806` steps) |
| **`4m`** | `4,229,568` | `192 / 6 / 6 / 768` | `3.15 MiB` | `64×2×512` = `65,536` | `2.4e-3 → 2.4e-4` | `8.5M` (`130` steps) | `84.6M` (`1,291` steps) | `211.5M` (`3,227` steps) | `423.0M` (`6,454` steps) |
| **`8m`** | `8,392,960` | `256 / 8 / 8 / 1024` | `6.25 MiB` | `64×2×512` = `65,536` | `2.0e-3 → 2.0e-4` | `16.8M` (`257` steps) | `167.9M` (`2,562` steps) | `419.6M` (`6,404` steps) | `839.3M` (`12,807` steps) |
| **`16m`** | `15,537,792` | `384 / 7 / 6 / 1536` | `11.58 MiB` | `64×2×512` = `65,536` | `1.5e-3 → 1.5e-4` | `31.1M` (`475` steps) | `310.8M` (`4,742` steps) | `776.9M` (`11,855` steps) | `1,553.8M` (`23,709` steps) |
| **`32m`** | `32,515,584` | `512 / 9 / 8 / 2048` | `24.23 MiB` | `64×2×512` = `65,536` | `1.2e-3 → 1.2e-4` | `65.1M` (`993` steps) | `650.3M` (`9,923` steps) | `1,625.8M` (`24,808` steps) | `3,251.6M` (`49,615` steps) |
| **`64m`** | `64,241,280` | `640 / 12 / 10 / 2560` | `47.86 MiB` | `64×2×512` = `65,536` | `9.0e-4 → 9.0e-5` | `128.5M` (`1,961` steps) | `1,284.8M` (`19,605` steps) | `3,212.1M` (`49,013` steps) | `6,424.2M` (`98,025` steps) |
| **`128m`** | `126,642,432` | `768 / 17 / 12 / 3072` | `94.36 MiB` | `32×4×512` = `65,536` | `6.0e-4 → 6.0e-5` | `253.3M` (`3,865` steps) | `2,532.8M` (`38,649` steps) | `6,332.1M` (`96,621` steps) | `12,664.3M` (`193,242` steps) |
| **`256m`** | `260,088,832` | `1024 / 20 / 16 / 4096` | `193.78 MiB` | `16×8×512` = `65,536` | `4.0e-4 → 4.0e-5` | `520.2M` (`7,937` steps) | `5,201.8M` (`79,373` steps) | `13,004.4M` (`198,432` steps) | `26,008.9M` (`396,864` steps) |
| **`512m`** | `511,175,808` | `1408 / 21 / 22 / 5632` | `380.86 MiB` | `8×16×512` = `65,536` | `3.0e-4 → 3.0e-5` | `1,022.4M` (`15,600` steps) | `10,223.5M` (`155,998` steps) | `25,558.8M` (`389,996` steps) | `51,117.6M` (`779,992` steps) |

---

## 3. Direct Training + Benchmark Commands (All 8 Rungs)

Build everything first:

```bash
make -C cuda all
```

### Option A — One-Command `tmux` Launcher (Recommended)

Prepares the 4K tokenizer + FineWeb-Edu corpus (with automatic `--resume` if interrupted) and launches the full scaling regression inside a detached `tmux` session:

```bash
# Launch 1M -> 512M Chinchilla (20x) regression in tmux (add --sweep-depth or --attach):
./cuda/scripts/launch_scaling_tmux.sh --rung all --regime chinchilla --attach

# Or run the scaling script directly; it prepares the per-rung corpora if needed:
./cuda/scripts/run_scaling_ladder.sh --rung all --regime chinchilla

# Smoke (2x), Supertrain (100x), or chinchilla + overtrain + supertrain:
./cuda/scripts/run_scaling_ladder.sh --rung all --regime smoke
./cuda/scripts/run_scaling_ladder.sh --rung 16m --regime supertrain
./cuda/scripts/run_scaling_ladder.sh --rung all --regime all --sweep-depth

# Run CPU-Optimal Overtrain (50x) on a specific rung (e.g. 16m or 32m):
./cuda/scripts/run_scaling_ladder.sh --rung 16m --regime overtrain

# Tune optimal layer count (shallow/wide vs balanced vs deep/narrow) at any rung:
./cuda/scripts/run_scaling_ladder.sh --rung 8m --regime chinchilla --sweep-depth

# Print the full Markdown comparison table from all recorded runs:
./output/cuda/build/axino-bench --show-table output/cuda/reports/scaling_ladder.jsonl
```

**Crash-safe and resumable.** The 128M rung trains at about 32K tok/s on one RTX 3090 at its `32×4×512` batch shape. The 512M rung is about 10.5K tok/s at `8×16×512`, so Chinchilla `20×` is roughly 11 days. `axino-1m` writes a resumable checkpoint every `--checkpoint-every` steps (default `500`; the newest 2 are kept as `output/relics/<run>/ckpt-step*.axinock`) and on `Ctrl-C` / `SIGTERM`. Rerunning the same `run_scaling_ladder.sh` command continues where it stopped: training passes `--resume` (weights, AdamW state, step and LR schedule), rungs whose `*-intel-cpu.axino` exists are not retrained, and a rung is benchmarked only once per `--out-jsonl`. Validation `val_loss`/`val_ppl` is written into `output/runs/<run>/metrics.jsonl`.

### Option B — Manual Per-Rung Training Commands (Chinchilla `20×` Steps)

*(Set `DATA=data/rungs/chinchilla/<rung>.bin`, `VAL=10000000`, `VOCAB=data/tokenizer/axion4k.vocab`. Use the Smoke `2×`, Overtrain `50×`, or Supertrain `100×` step counts from the table above and the matching `data/rungs/<regime>/<rung>.bin`. Add `--resume` to continue an interrupted run; keep `--steps`, `--micro-batch`, `--n-microbatches` and `--seed` unchanged.)*

```bash
# 1M (1,017,152 params | 20.3M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 64 --n-layers 10 --n-heads 2 --d-ff 256 --seq-len 512 \
  --micro-batch 64 --n-microbatches 1 --steps 621 --lr 4.0e-3 --min-lr 4.0e-4 --warmup-steps 50 --eval-every 100 \
  --run-name axino-1m-c20

# 2M (2,229,888 params | 44.6M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 128 --n-layers 6 --n-heads 4 --d-ff 512 --seq-len 512 \
  --micro-batch 64 --n-microbatches 1 --steps 1362 --lr 3.0e-3 --min-lr 3.0e-4 --warmup-steps 100 --eval-every 200 \
  --run-name axino-2m-c20

# 4M (4,229,568 params | 84.6M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 192 --n-layers 6 --n-heads 6 --d-ff 768 --seq-len 512 \
  --micro-batch 64 --n-microbatches 2 --steps 1291 --lr 2.4e-3 --min-lr 2.4e-4 --warmup-steps 100 --eval-every 200 \
  --run-name axino-4m-c20

# 8M (8,392,960 params | 167.9M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 256 --n-layers 8 --n-heads 8 --d-ff 1024 --seq-len 512 \
  --micro-batch 64 --n-microbatches 2 --steps 2562 --lr 2.0e-3 --min-lr 2.0e-4 --warmup-steps 200 --eval-every 250 \
  --run-name axino-8m-c20

# 16M (15,537,792 params | 310.8M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 384 --n-layers 7 --n-heads 6 --d-ff 1536 --seq-len 512 \
  --micro-batch 64 --n-microbatches 2 --steps 4742 --lr 1.5e-3 --min-lr 1.5e-4 --warmup-steps 300 --eval-every 500 \
  --run-name axino-16m-c20

# 32M (32,515,584 params | 650.3M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 512 --n-layers 9 --n-heads 8 --d-ff 2048 --seq-len 512 \
  --micro-batch 64 --n-microbatches 2 --steps 9923 --lr 1.2e-3 --min-lr 1.2e-4 --warmup-steps 500 --eval-every 500 \
  --run-name axino-32m-c20

# 64M (64,241,280 params | 1,284.8M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 640 --n-layers 12 --n-heads 10 --d-ff 2560 --seq-len 512 \
  --micro-batch 64 --n-microbatches 2 --steps 19605 --lr 9.0e-4 --min-lr 9.0e-5 --warmup-steps 1000 --eval-every 1000 \
  --run-name axino-64m-c20

# 128M (126,642,432 params | 2,532.8M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 768 --n-layers 17 --n-heads 12 --d-ff 3072 --seq-len 512 \
  --micro-batch 32 --n-microbatches 4 --steps 38649 --lr 6.0e-4 --min-lr 6.0e-5 --warmup-steps 1500 --eval-every 1000 \
  --run-name axino-128m-c20

# 256M (260,088,832 params | 5,201.8M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 1024 --n-layers 20 --n-heads 16 --d-ff 4096 --seq-len 512 \
  --micro-batch 16 --n-microbatches 8 --steps 79373 --lr 4.0e-4 --min-lr 4.0e-5 --warmup-steps 1500 --eval-every 1000 \
  --run-name axino-256m-c20

# 512M (511,175,808 params | 10,223.5M tokens)
./output/cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 1408 --n-layers 21 --n-heads 22 --d-ff 5632 --seq-len 512 \
  --micro-batch 8 --n-microbatches 16 --steps 155998 --lr 3.0e-4 --min-lr 3.0e-5 --warmup-steps 1500 --eval-every 1000 \
  --run-name axino-512m-c20
```

After each run, score its exported Intel Linux CPU target (`*-intel-cpu.axino`) with the quality bench, including official BLiMP and ARC-Easy:

```bash
./output/cuda/build/axino-bench \
  --relic output/relics/<run-name>/targets/intel-cpu/<run-name>-intel-cpu.axino \
  --label <run-name> \
  --data "$DATA" --val-tokens "$VAL" --vocab "$VOCAB" \
  --blimp data/evals/blimp.jsonl --arc-easy data/evals/arc_easy.jsonl \
  --trained-tokens <tokens> \
  --out-jsonl output/cuda/reports/scaling_ladder.jsonl
```

---

## 4. Layer-Depth Sweep Matrix (Configuring Layers for Max CPU Quality × Speed)

At a fixed parameter budget, **shallow/wide** models have fewer sequential layer barriers and longer AVX2+FMA3 dot products (faster CPU tok/s), while **deep/narrow** models often achieve lower perplexity per parameter (MobileLLM / SmolLM2 insight). Run `--sweep-depth` on any rung to test all three shapes and pick the Pareto winner on `axino-bench`:

| Rung | Shallow / Wide (Fastest CPU) | Balanced (Default) | Deep / Narrow (Richest Reasoning) |
|---|---|---|---|
| `1m` | `d=96, L=2, H=3` (`1.01M`) | `d=64, L=10, H=2` (`1.02M`) | `d=64, L=12, H=2` (`1.12M`) |
| `2m` | `d=160, L=3, H=5` (`2.23M`) | `d=128, L=6, H=4` (`2.23M`) | `d=96, L=13, H=3` (`2.23M`) |
| `4m` | `d=224, L=4, H=7` (`4.25M`) | `d=192, L=6, H=6` (`4.23M`) | `d=160, L=9, H=5` (`4.08M`) |
| `8m` | `d=320, L=5, H=5` (`8.77M`) | `d=256, L=8, H=8` (`8.39M`) | `d=192, L=15, H=6` (`8.21M`) |
| `16m` | `d=448, L=5, H=7` (`15.72M`) | `d=384, L=7, H=6` (`15.54M`) | `d=320, L=11, H=5` (`16.15M`) |
| `32m` | `d=640, L=5, H=10` (`29.83M`) | `d=512, L=9, H=8` (`32.52M`) | `d=384, L=16, H=6` (`31.47M`) |
| `64m` | `d=768, L=8, H=12` (`62.93M`) | `d=640, L=12, H=10` (`64.24M`) | `d=512, L=19, H=8` (`63.98M`) |
| `128m` | `d=896, L=12, H=14` (`122.97M`) | `d=768, L=17, H=12` (`126.64M`) | `d=640, L=25, H=10` (`128.16M`) |
| `256m` | `d=1152, L=15, H=18` (`248.35M`) | `d=1024, L=20, H=16` (`260.09M`) | `d=768, L=36, H=12` (`261.15M`) |
| `512m` | `d=1536, L=18, H=24` (`522.25M`) | `d=1408, L=21, H=22` (`511.18M`) | `d=1024, L=40, H=16` (`511.79M`) |

---

## 5. What `axino-bench` Measures

Every model is scored on the exact deployed **Intel x86-64 Linux AVX2+FMA3 MXFP6 KV-cached** runtime (`IntelCpuInferEngine`). Each run takes the same exams:

1. **Exam 1 — Held-out FineWeb-Edu (`val_ce`, `val_ppl`, `val_bpb`):** Deterministic teacher-forced evaluation on the shared 10M-token validation tail. Default slice is `64` sequences of length `512`. Bits-per-byte uses the decoded UTF-8 length of the scored tokens, so scores stay comparable even if tokenization differs.
2. **Exam 2 — 64 harder quality probes (`probe_acc_pct`, `probe_margin`, per-category accuracies):** Zero-shot minimal-pair log-likelihood on closer distractors than the original candles, 16 items each in science, reasoning, grammar, and math/code. Random baseline = `50.0%`.
3. **Exam 3 — Generation quality (`gen_distinct1`, `gen_distinct2`, `gen_repeat_pct`, `gen_mean_logprob`):** Greedy decode of `64` tokens from 8 fixed prompts. Distinct-n measures diversity; repeat percent catches stuck loops.
4. **Exam 4 — Official BLiMP (`blimp_acc_pct`, `blimp_margin`):** Linguistic minimal pairs from `nyu-mll/blimp`. During the ladder sweep, each run scores a fixed subset of the first `50` pairs per phenomenon (`3,350` pairs) and labels the row `blimp_full: false`. After the sweep, Pareto winners are re-scored on the full `66,993` pairs. Random baseline = `50.0%`. Prepared by `scripts/prepare_eval_sets.py` into `data/evals/blimp.jsonl`.
5. **Exam 5 — Official ARC-Easy (`arc_easy_acc_pct`, `arc_easy_acc_norm_pct`):** 2,376 AI2 ARC-Easy test questions, scored zero-shot with the lm-eval prompt `Question: …\nAnswer:`. Reports raw accuracy and length-normalized accuracy. Random baseline ≈ `25%`. Prepared into `data/evals/arc_easy.jsonl`.

Quality exams run on the CUDA relic with default batch `128`. Each model then gets an Intel CPU speed test: `128` prefill tokens and `256` decode tokens, median of 3 passes, reporting decode tok/s and TTFT on `1` CPU thread and on `4` CPU threads.

BLiMP and ARC-Easy are evaluation-only. Do not mix them into training corpora. The original **32 Standard Candles** (`candle_acc_pct`, `candle_margin`) are still logged for continuity. Speed and memory: `cpu1_decode_tok_s`, `cpu4_decode_tok_s`, `cpu1_ttft_ms`, `cpu4_ttft_ms`, `relic_mb`, `cpu_ram_mb`. `cpu_decode_tok_s` remains the 1-CPU decode rate.

**Quality score** averages the three exams on a 0–100 scale:

- Exam 1: `100 / (1 + val_bpb)`
- Exam 2: probe accuracy percent
- Exam 3: `100 * distinct2 * (1 - repeat_fraction)`

**Composite CPU Pareto Score:** $\text{cpu\_pareto\_score} = \frac{100}{\text{val\_ppl}} \times \sqrt{\text{cpu\_decode\_tok\_s}}$ — rewards lower perplexity while penalizing slow CPU architectures.
