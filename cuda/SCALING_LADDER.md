# Axino Scaling Ladder & CPU Model Regression (`release/0.0.2`)

> **Goal:** Systematically scale **Axino** across `1M → 2M → 4M → 8M → 16M → 32M → 64M → 128M` parameters on **FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)** in **OCP MXFP6**, empirically tuning layer depth and token budget with a fixed benchmark (**Axino Standard Candles**) to build the strongest small model that runs blazingly fast on a CPU-only machine.

---

## 1. Prepare FineWeb-Edu Data (Single Consistent 4K BPE Corpus)

Using one consistent `4,096`-token SentencePiece vocabulary (`data/tokenizer/axion4k.{model,vocab}`) across all 8 rungs guarantees that **FineWeb-Edu validation cross-entropy (`val_ce`)**, **perplexity (`val_ppl`)**, and **Standard Candles** scores are **100% apples-to-apples comparable** from `1M` to `128M`.

```bash
# Step 1: Train the 4K FineWeb-Edu SentencePiece tokenizer once (produces .model + .vocab)
uv run scripts/train_tokenizer.py \
  --out-dir data/tokenizer --prefix axion4k --vocab-size 4096
```

Prepare the corpus sized for the furthest rung you plan to run (each tier includes a fixed **10M-token held-out validation tail** so every rung is evaluated on the exact same held-out data):

```bash
# Tier A — Covers Chinchilla (20x) through 16M, or Overtrain (50x) through 8M (~1.02 GB)
uv run scripts/prepare_data.py \
  --tokens 510000000 --train-tokens 500000000 --val-tokens 10000000 \
  --out data/fineweb_edu_500M_axion4k.bin \
  --tokenizer data/tokenizer/axion4k.model \
  --meta data/meta_500m_axion4k.json

# Tier B — Covers Chinchilla (20x) across ALL 8 rungs (1M -> 128M) (~5.22 GB)
uv run scripts/prepare_data.py \
  --tokens 2610000000 --train-tokens 2600000000 --val-tokens 10000000 \
  --dataset-prefix sample/10BT/ \
  --out data/fineweb_edu_2.6B_axion4k.bin \
  --tokenizer data/tokenizer/axion4k.model \
  --meta data/meta_2.6b_axion4k.json

# Tier C — Covers CPU-Optimal Overtrain (50x) across ALL 8 rungs (1M -> 128M) (~13.02 GB)
uv run scripts/prepare_data.py \
  --tokens 6510000000 --train-tokens 6500000000 --val-tokens 10000000 \
  --dataset-prefix sample/10BT/ \
  --out data/fineweb_edu_6.5B_axion4k.bin \
  --tokenizer data/tokenizer/axion4k.model \
  --meta data/meta_6.5b_axion4k.json
```

---

## 2. Exact `1M → 128M` Scaling Regression Ladder

All shapes keep `d_model` and `d_ff` multiples of `32` (for OCP MXFP6 block-32 and Intel AVX2+FMA3 SIMD alignment) and even `head_dim` (`32` or `64`) for interleaved RoPE. Every rung trains in `--precision fp6` on a single 24 GB RTX 3090 and automatically exports all **3 inference targets** (`cuda`, `apple-gpu`, `intel-cpu`).

### Token Budget Regimes
- **Chinchilla Optimal (`20 × N` tokens):** Fastest compute-optimal scaling regression to map the loss curve across all 8 rungs.
- **CPU Inference-Optimal Overtrain (`50 × N` tokens):** Small CPU models are deployed billions of times after training; overtraining `2.5×` past Chinchilla dramatically improves small-model quality at **zero extra CPU inference latency**.

| Rung | Exact Params | Shape (`d / L / H / d_ff`) | `MXFP6` Size | Batch (`mb×nm×S` = tok/step) | Peak LR → Min LR | Chinchilla `20×` Tokens (Steps) | Overtrain `50×` Tokens (Steps) |
|---|---:|---|---:|---|---|---:|---:|
| **`1m`** | `1,017,152` | `64 / 10 / 2 / 256` | `0.76 MiB` | `8×8×512` = `32,768` | `4.0e-3 → 4.0e-4` | `20.3M` (`621` steps) | `50.9M` (`1,553` steps) |
| **`2m`** | `2,229,888` | `128 / 6 / 4 / 512` | `1.66 MiB` | `8×8×512` = `32,768` | `3.0e-3 → 3.0e-4` | `44.6M` (`1,362` steps) | `111.5M` (`3,403` steps) |
| **`4m`** | `4,229,568` | `192 / 6 / 6 / 768` | `3.15 MiB` | `8×16×512` = `65,536` | `2.4e-3 → 2.4e-4` | `84.6M` (`1,291` steps) | `211.5M` (`3,227` steps) |
| **`8m`** | `8,392,960` | `256 / 8 / 8 / 1024` | `6.25 MiB` | `8×16×512` = `65,536` | `2.0e-3 → 2.0e-4` | `167.9M` (`2,562` steps) | `419.6M` (`6,404` steps) |
| **`16m`** | `15,537,792` | `384 / 7 / 6 / 1536` | `11.58 MiB` | `8×16×512` = `65,536` | `1.5e-3 → 1.5e-4` | `310.8M` (`4,742` steps) | `776.9M` (`11,855` steps) |
| **`32m`** | `32,515,584` | `512 / 9 / 8 / 2048` | `24.23 MiB` | `4×32×512` = `65,536` | `1.2e-3 → 1.2e-4` | `650.3M` (`9,923` steps) | `1,625.8M` (`24,808` steps) |
| **`64m`** | `64,241,280` | `640 / 12 / 10 / 2560` | `47.86 MiB` | `4×32×512` = `65,536` | `9.0e-4 → 9.0e-5` | `1,284.8M` (`19,605` steps) | `3,212.1M` (`49,013` steps) |
| **`128m`** | `126,642,432` | `768 / 17 / 12 / 3072` | `94.36 MiB` | `2×64×512` = `65,536` | `6.0e-4 → 6.0e-5` | `2,532.8M` (`38,649` steps) | `6,332.1M` (`96,621` steps) |

---

## 3. Direct Training + Benchmark Commands (All 8 Rungs)

Build everything first:

```bash
make -C cuda all
```

### Option A — One-Command `tmux` Launcher (Recommended)

Prepares the 4K tokenizer + FineWeb-Edu corpus (with automatic `--resume` if interrupted) and launches the full scaling regression inside a detached `tmux` session:

```bash
# Launch 1M -> 128M Chinchilla (20x) regression in tmux (add --sweep-depth or --attach):
./cuda/scripts/launch_scaling_tmux.sh --rung all --regime chinchilla --attach

# Or run the scaling script directly when data is already prepared:
./cuda/scripts/run_scaling_ladder.sh \
  --rung all --regime chinchilla \
  --data data/fineweb_edu_2.6B_axion4k.bin --val-tokens 10000000 \
  --vocab data/tokenizer/axion4k.vocab

# Run CPU-Optimal Overtrain (50x) on a specific rung (e.g. 16m or 32m):
./cuda/scripts/run_scaling_ladder.sh \
  --rung 16m --regime overtrain \
  --data data/fineweb_edu_2.6B_axion4k.bin --val-tokens 10000000 \
  --vocab data/tokenizer/axion4k.vocab

# Tune optimal layer count (shallow/wide vs balanced vs deep/narrow) at any rung:
./cuda/scripts/run_scaling_ladder.sh \
  --rung 8m --regime chinchilla --sweep-depth \
  --data data/fineweb_edu_500M_axion4k.bin --val-tokens 10000000 \
  --vocab data/tokenizer/axion4k.vocab

# Print the full Markdown comparison table from all recorded runs:
./cuda/build/axino-bench --show-table cuda/reports/scaling_ladder.jsonl
```

### Option B — Manual Per-Rung Training Commands (Chinchilla `20×` Steps)

*(Set `DATA=data/fineweb_edu_2.6B_axion4k.bin`, `VAL=10000000`, `VOCAB=data/tokenizer/axion4k.vocab`. Multiply `--steps` by `2.5` for Overtrain `50×`.)*

```bash
# 1M (1,017,152 params | 20.3M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 64 --n-layers 10 --n-heads 2 --d-ff 256 --seq-len 512 \
  --micro-batch 8 --n-microbatches 8 --steps 621 --lr 4.0e-3 --min-lr 4.0e-4 --warmup-steps 50 --eval-every 100 \
  --run-name axino-1m-c20

# 2M (2,229,888 params | 44.6M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 128 --n-layers 6 --n-heads 4 --d-ff 512 --seq-len 512 \
  --micro-batch 8 --n-microbatches 8 --steps 1362 --lr 3.0e-3 --min-lr 3.0e-4 --warmup-steps 100 --eval-every 200 \
  --run-name axino-2m-c20

# 4M (4,229,568 params | 84.6M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 192 --n-layers 6 --n-heads 6 --d-ff 768 --seq-len 512 \
  --micro-batch 8 --n-microbatches 16 --steps 1291 --lr 2.4e-3 --min-lr 2.4e-4 --warmup-steps 100 --eval-every 200 \
  --run-name axino-4m-c20

# 8M (8,392,960 params | 167.9M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 256 --n-layers 8 --n-heads 8 --d-ff 1024 --seq-len 512 \
  --micro-batch 8 --n-microbatches 16 --steps 2562 --lr 2.0e-3 --min-lr 2.0e-4 --warmup-steps 200 --eval-every 250 \
  --run-name axino-8m-c20

# 16M (15,537,792 params | 310.8M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 384 --n-layers 7 --n-heads 6 --d-ff 1536 --seq-len 512 \
  --micro-batch 8 --n-microbatches 16 --steps 4742 --lr 1.5e-3 --min-lr 1.5e-4 --warmup-steps 300 --eval-every 500 \
  --run-name axino-16m-c20

# 32M (32,515,584 params | 650.3M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 512 --n-layers 9 --n-heads 8 --d-ff 2048 --seq-len 512 \
  --micro-batch 4 --n-microbatches 32 --steps 9923 --lr 1.2e-3 --min-lr 1.2e-4 --warmup-steps 500 --eval-every 500 \
  --run-name axino-32m-c20

# 64M (64,241,280 params | 1,284.8M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 640 --n-layers 12 --n-heads 10 --d-ff 2560 --seq-len 512 \
  --micro-batch 4 --n-microbatches 32 --steps 19605 --lr 9.0e-4 --min-lr 9.0e-5 --warmup-steps 1000 --eval-every 1000 \
  --run-name axino-64m-c20

# 128M (126,642,432 params | 2,532.8M tokens)
./cuda/build/axino-1m --precision fp6 --data "$DATA" --dtype uint16 --vocab-size 4096 --val-tokens "$VAL" \
  --d-model 768 --n-layers 17 --n-heads 12 --d-ff 3072 --seq-len 512 \
  --micro-batch 2 --n-microbatches 64 --steps 38649 --lr 6.0e-4 --min-lr 6.0e-5 --warmup-steps 1500 --eval-every 1000 \
  --run-name axino-128m-c20
```

After each run, score its exported Intel Linux CPU target (`*-intel-cpu.axino`) with **Axino Standard Candles**:

```bash
./cuda/build/axino-bench \
  --relic relics/<run-name>/targets/intel-cpu/<run-name>-intel-cpu.axino \
  --label <run-name> \
  --data "$DATA" --val-tokens "$VAL" --vocab "$VOCAB" \
  --trained-tokens <tokens> \
  --out-jsonl cuda/reports/scaling_ladder.jsonl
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

---

## 5. What `axino-bench` Measures ("Standard Candles")

Every model is scored on the exact deployed **Intel x86-64 Linux AVX2+FMA3 MXFP6 KV-cached** runtime (`IntelCpuInferEngine`):
1. **FineWeb-Edu Held-Out Validation CE & Perplexity (`val_ce`, `val_ppl`):** Deterministic teacher-forced evaluation on the held-out validation tail.
2. **32 Fixed Standard Candles (`candle_acc_pct`, `candle_margin`):** Zero-shot minimal-pair log-likelihood accuracy & margin across 4 categories: Science (8), Reasoning/Common Sense (8), Grammar/Coherence (8), and Math/Code (8). Random baseline = `50.0%` (`0.00` nats margin).
3. **CPU Inference Speed (`cpu_decode_tok_s`, `cpu_prefill_tok_s`, `ttft_ms`):** Real KV-cached decode speed and 64-token time-to-first-token on CPU.
4. **Memory Footprint (`relic_mb`, `cpu_ram_mb`):** Exact MXFP6 binary size and total runtime CPU RAM.
5. **Composite CPU Pareto Score:** $\text{cpu\_pareto\_score} = \frac{100}{\text{val\_ppl}} \times \sqrt{\text{cpu\_decode\_tok\_s}}$ — rewards lower perplexity while penalizing slow CPU architectures.
