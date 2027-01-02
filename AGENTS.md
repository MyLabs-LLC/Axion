# AGENTS.md — Axion Repository Guide for Coding Agents

> Authoritative architectural, operational, and contract summary for AI coding agents working in this repository. Keep this file aligned with implemented code (not aspirational design docs).

---

## 1. Project Overview

**Axion** is a pure-PyTorch distributed language-model pretraining scaffold for consumer GPUs (`RTX 3090 24 GB`, Ampere `sm_86`, 8 CPU cores, 32 GB RAM per node) connected over slow commodity links (1 GbE LAN today, WAN in planned milestones).

- **Current production target:** `configs/axion_1b.yaml` — a **1.275B-parameter**, **32K-context** decoder-only transformer (`macho-1b-finewebedu-20b`, 20B FineWeb-Edu tokens, 305,176 steps) split across 3 pipeline stages on `Subhalo-0` (`oblivion`, `oblivion1`, `oblivion2`), supervised by `systemd/axion-1b-pretrain.service`.
- **Previous scale target:** `configs/axion_250m.yaml` — 234.9M parameters trained on 5B FineWeb-Edu tokens.
- **No heavy distributed frameworks:** Uses pure `torch` + `torch.distributed` (NCCL P2P + Gloo control). Do not introduce DeepSpeed, Megatron, FairScale, Accelerate, `torch.distributed.rpc`, or Ray without explicit user approval.

### Implemented vs. Planned (Read Before Trusting Design Docs)

Several markdown documents (`CLAUDE.md`, `3B-Model.md`, `3B-8Node-WAN-Design.md`, `PII-Industry-Tiny-Model.md`) describe future milestones or proposals. Do not assume planned modules exist:

| Area | Implemented Today | Planned / Design Docs Only |
|---|---|---|
| **Model family** | Dense decoder (`src/axion/model.py`, `src/axion/hf/`) at 1M / 25M / 250M / 1.275B | 3B 46-layer decoder (`3B-8Node-WAN-Design.md`); tiny bidirectional CPU PII/NAICS encoder `src/axion_pii/` (`PII-Industry-Tiny-Model.md`) |
| **Pipeline parallelism** | Hard-coded **3-stage GPipe** (all-forward, then reverse all-backward) in `src/axion/train_pipeline.py` & `src/axion/stages.py` | 1F1B (`schedule.py` / `Schedule1F1B`), 8-stage heterogeneous layer maps (`[5,6,6,6,6,6,6,5]`) |
| **WAN / Transport** | Blocking per-tensor P2P (`src/axion/dark_photon.py`) over 1 GbE LAN | DiLoCo / Lensing (`lensing.py`), WireGuard mesh, 8-bit boundary activation/grad compression, `netem.sh` |
| **Data loading** | Full `uint16` `.bin` memmap validated on **all 3 ranks** (`src/axion/data.py`) | Endpoint-only corpus storage (stages 0 & 7) with sample descriptors for middle stages |
| **Checkpointing** | Per-rank local `stage{r}-step{s:08d}.pt` with local pruning + `newest_common_checkpoint()` intersection | Two-phase globally committed atomic manifest across 8 stages + throttled off-node backups |
| **Export & eval** | 3-stage `merge_ckpt.py`, `evaluate_relic.py`, `evaluate_benchmarks.py` (`lm-eval`), `haloscope.py`, HF SafeTensors + custom code export (`export_hf.py`, `publish_hf_checkpoint.sh`) | 8-stage export; ONNX FP32/INT8 CPU export for `axion_pii`; Petals-style serving (`the Portal`) |

### Dark-Sector Naming Policy

Physics terms appear in prose, milestones, logs, and operational scripts; **core ML files in `src/axion/` keep plain, greppable names** (flavor never beats clarity):

- **Axion**: the PyTorch model (`axion-1m`, `axion-25m`, `axion-250m`, `axion-1b`).
- **Axino**: the lean, native C++20 + CUDA sibling model (`axino-1p`, `cuda/`).
- **Subhalo (`Subhalo-0`)**: a 3-node LAN cluster holding one pipeline-sharded replica (`scripts/sync_subhalo.sh`).
- **macho (`macho0`..`macho2`)**: individual GPU node (`oblivion`, `oblivion1`, `oblivion2`).
- **dark photon**: P2P transport wrapper (`src/axion/dark_photon.py`).
- **relic**: checkpoint (`output/relics/`); `relic-0-PQ` is the untrained initialized state.
- **misalignment**: weight initialization (`misalignment_init` in `src/axion/model.py`).
- **haloscope**: autoregressive checkpoint sampler (`scripts/haloscope.py`).
- **rotation curve**: metrics summary script (`scripts/rotation_curve.py`).
- **Big Rip**: divergence guard in `src/axion/metrics.py` (halts on NaN/Inf or >3× trailing median loss).
- **the CMB**: tokenized FineWeb-Edu `uint16` corpus in `data/`.
- **Lensing / Lens / Hubble tension / Bullet Cluster / the Portal / Quintessence**: planned WAN DiLoCo, chaos, serving, and MoE milestones (see `CLAUDE.md`).

---

## 2. Repository Structure

```text
src/axion/
  config.py            # Frozen dataclasses (ModelConfig, TrainConfig, DataConfig, AxionConfig) + load_config()
  model.py             # RMSNorm, interleaved RotaryEmbedding, fused-QKV MHA, GELU MLP, AxionModel, misalignment_init
  stages.py            # layer_range() + 3-stage StageModule (rank 0: embed+L, rank 1: L, rank 2: L+norm+head+loss)
  params.py            # Exact analytical param counts (total, per-layer, per-stage)
  data.py              # TokenSource (uint16 memmap + strict metadata/SHA256 validation) + stateless batch_for_step()
  dark_photon.py       # P2P send()/recv() via batch_isend_irecv + TransferStats byte/ms accounting
  train_single.py      # Minimal single-device FP32 baseline trainer (no resume/eval/bf16)
  train_pipeline.py    # 3-rank torchrun GPipe trainer (BF16 autocast, AdamW, warmup+cosine, global clip, checkpoints)
  checkpoints.py       # stage{r}-step{s:08d}.pt filename parsing + newest_common_checkpoint() intersection
  metrics.py           # JsonlLogger (+ Big Rip guard), read_metrics(), truncate_metrics_after_step()
  utils.py             # set_seed(), local_rank(), default_device()
  hf/
    configuration_axion.py  # HF PretrainedConfig (model_type="axion", Transformers 4 & 5 compatible)
    modeling_axion.py       # HF AxionModel & AxionForCausalLM (DynamicCache, SDPA/eager, interleaved RoPE)

configs/               # 7 YAML training/smoke configs (1m, 25m, 250m, 250m_smoke, 1b_week, 1b, 1b_smoke)
cuda/                  # Axino: pure C++20 + CUDA track (no Python/PyTorch), starting with axino-1p
scripts/               # Operational CLI tools & shell scripts (data, sync, launch, supervise, eval, export)
systemd/               # User unit systemd/axion-1b-pretrain.service for resilient 1B pretraining
tests/                 # 9 CPU-only pytest files (22 tests) covering contracts, params, HF parity, and supervision
```

**Gitignored local runtime directories (never commit):** `data/` for corpora/tokenizers, and `output/` for runs, relics, reports, builds, and other generated artifacts. Deleting `output/` does not remove `data/`.

---

## 3. Model Architecture & Config Reference

### Exact Architecture (`src/axion/model.py` & `src/axion/hf/modeling_axion.py`)

Do **not** assume Llama/GQA/SwiGLU defaults when modifying models, parameter formulas, or export code:

- **Norm:** Pre-norm `RMSNorm` (`eps=1e-6`), computed in activation dtype (no explicit FP32 upcast).
- **Attention (`CausalSelfAttention`):** Standard **MHA** (`n_kv_heads == n_heads`, **not GQA**), **no QK-norm**, bias-free fused `qkv = Linear(d, 3*d)` and `proj = Linear(d, d)`, `F.scaled_dot_product_attention(..., is_causal=True)`.
- **RoPE (`RotaryEmbedding`):** **Interleaved even/odd pairing** (`x[..., 0::2]`, `x[..., 1::2]`), **not** half-split `rotate_half`. Training precomputes non-persistent FP32 `cos`/`sin` buffers of length `seq_len`; HF `AxionRotaryEmbedding` computes them dynamically from `position_ids` for KV caching.
- **MLP:** 2-layer bias-free **GELU** (`F.gelu` exact erf): `fc: d -> d_ff`, `proj: d_ff -> d` (**not SwiGLU**).
- **Embeddings:** Untied `embed` and `lm_head` across all configs (`tie_embeddings: false`).
- **Activation Checkpointing:** Per-`TransformerBlock` via `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when `cfg.activation_checkpointing and self.training`.
- **Init (`misalignment_init`):** `N(0, 0.02)` for all `Linear`/`Embedding`; square `Linear` layers (`in_features == out_features`) rescaled to `N(0, 0.02 / sqrt(2 * n_layers))`. Note: this scales `attn.proj`, not `mlp.proj` (when `d_ff != d_model`).
- **Loss shift convention:** Training `AxionModel` / `StageModule.loss` expect **pre-shifted** `labels`; HF `AxionForCausalLM` shifts internally via `self.loss_function`.

### Config Matrix (`configs/`)

All configs use `optimizer: adamw`, `betas: [0.9, 0.95]`, `lr_schedule: cosine`, `weight_decay: 0.1`, `grad_clip: 1.0`, `precision: bf16`, `tie_embeddings: false`, `seed: 1337`.

| Config | Total Params | Shape (`V / d / L / H / d_ff`) | `seq_len` / `rope_theta` / `act_ckpt` | 3-Stage Layers | Batch (`mb × nm = tok/step`) | Purpose |
|---|---|---|---|---|---|---|
| `axion_1m.yaml` | 2,229,888 | `4096 / 128 / 6 / 4 / 512` | `512 / 10000 / false` | `0-1, 2-3, 4-5` | `8 × 16 = 65,536` | Fast M1 smoke & default CLI config |
| `axion_25m.yaml` | 29,368,832 | `4096 / 512 / 8 / 8 / 2048` | `512 / 10000 / false` | `0-2, 3-5, 6-7` | `2 × 8 = 8,192` | `run_experiments.py` 25M sweep base |
| `axion_250m.yaml` | 234,914,816 | `16384 / 1024 / 16 / 16 / 4096` | `1024 / 10000 / false` | `0-5, 6-10, 11-15` | `2 × 4 = 8,192` | 5B-token pretrain (`5B` train + `10M` val) |
| `axion_250m_smoke.yaml` | 234,914,816 | Same as `250m` | `1024 / 10000 / false` | `0-5, 6-10, 11-15` | `2 × 4 = 8,192` | 1-step synthetic smoke (`allow_synthetic: true`) |
| `axion_1b_week.yaml` | 1,224,837,120 | `4096 / 2048 / 24 / 16 / 8192` | `512 / 10000 / false` | `0-7, 8-15, 16-23` | `1 × 2 = 1,024` | Legacy 586M-token 1B week config |
| `axion_1b.yaml` | 1,275,168,768 | `16384 / 2048 / 24 / 16 / 8192` | `32768 / 500000 / true` | `0-7, 8-15, 16-23` | `1 × 2 = 65,536` | Active production 20B-token 32K pretrain |
| `axion_1b_smoke.yaml` | 1,275,168,768 | Same as `1b` | `32768 / 500000 / true` | `0-7, 8-15, 16-23` | `1 × 2 = 65,536` | 1-step synthetic 32K VRAM smoke (`allow_synthetic: true`) |

**Config gotchas (`src/axion/config.py`):** `optimizer` and `lr_schedule` are declarative only (trainers hardcode `AdamW`; `train_pipeline.py` always uses linear warmup + cosine decay; `train_single.py` uses constant `lr` and FP32). `total_tokens` does not auto-set `--steps` inside trainers (`run_week_training.py` computes `ceil(token_target / tokens_per_step)`).

---

## 4. Core Operational Contracts

### Data & Tokenizer (`src/axion/data.py`, `scripts/train_tokenizer.py`, `scripts/prepare_data.py`)
- Corpora are flat `np.uint16` memmaps (`vocab_size <= 65,536`), with training tokens in `[0, train_tokens)` and held-out validation tokens strictly at the tail `[train_tokens, train_tokens + val_tokens)`.
- `DataConfig.allow_synthetic` defaults to `False`; missing `.bin` files hard-fail unless explicitly enabled (e.g., smoke configs / unit tests).
- When `meta_path` is configured, `TokenSource` strictly enforces exact token count, `source == "HuggingFaceFW/fineweb-edu"`, `config == normalize_dataset_prefix(dataset_prefix).strip("/").replace("/", "-")`, `dtype == "uint16"`, `tokenizer_vocab_size == model.vocab_size`, and (when `tokenizer_path` is set) exact `tokenizer_sha256`.
- `batch_for_step()` is stateless and closed-form from `(step, microbatch, micro_batch, n_microbatches, seq_len, seed, split_tokens)`. Changing batch/seq/seed/corpus size changes the resumed token stream.
- `prepare_data.py --resume` replays the FineWeb-Edu stream from token 0 and verifies exact prefix equality (`np.array_equal`) up to the chunk-aligned resume point before appending.
- `scripts/prepare_rung_corpora.py` builds per-rung FineWeb-Edu corpora under `data/rungs/<regime>/<rung>.bin` from `sample/100BT`: each train split matches that rung's Smoke (`2×`), Chinchilla (`20×`), Overtrain (`50×`), or Supertrain (`100×`) token budget through the `512m` rung, `--regime all` prepares chinchilla, overtrain, and supertrain, and every rung shares the same 10M-token held-out validation tail. Existing `sample/10BT` ladder corpora are rebuilt when the stored prefix does not match.

### Distributed Pipeline & Comms (`src/axion/train_pipeline.py`, `src/axion/dark_photon.py`)
- Hard-coded to `world == 3` (`stage_01_group = [0, 1]`, `stage_12_group = [1, 2]`, plus a dedicated Gloo `control_group` when using NCCL).
- **NCCL deadlock guard:** `dist.barrier(group=control_group)` between `pipeline_train_step` (P2P) and `global_clip_grad_norm` (NCCL `all_reduce`) is load-bearing — do not remove it.
- All inter-stage sends/recvs must go through `dark_photon.{send,recv}` (fixed tag bases: `ACT_BASE=1000`, `GRAD_BASE=2000`, `EVAL_ACT_BASE=3000`; auto-stages CUDA tensors to CPU if using Gloo).
- **LR warmup indexing:** `learning_rate(step, total_steps, cfg)` is 0-indexed and returns `lr * (step + 1) / warmup_steps` for `step < warmup_steps` (never 0 at step 0). `total_steps` comes from `--steps`, so keep `--steps` consistent across resumes.

### Checkpointing, Supervision & Lock Semantics
- Periodic checkpoints save atomically (`.tmp` → `.replace()`) as `output/relics/<run>/stage{rank}-step{step:08d}.pt` containing model, optimizer, and CPU/CUDA RNG states.
- `scripts/run_week_training.py --resume-training` discovers checkpoints across all 3 hosts and resumes from `newest_common_checkpoint()` (`src/axion/checkpoints.py`); rank 0 calls `truncate_metrics_after_step()` before appending to `output/runs/<run>/metrics.jsonl`.
- **Exit code `75` lock contract:** `scripts/launch_m1.sh` holds a non-blocking `flock -n` on `output/runs/<run>/.launch.lock` and exits `75` if already running; `run_week_training.py` treats `75` as `already_running` and exits `0`; `systemd/axion-1b-pretrain.service` sets `RestartPreventExitStatus=75`. Never alter exit code `75`.
- **Supervisor adoption contract (`scripts/supervise_existing_training.sh`):** Adopts live runs via `pgrep -f "axion\.train_pipeline.*--run-name[[:space:]]+${RUN_NAME}"` and checks completion from the last line of `metrics.jsonl` using `sed -nE 's/.*"optimizer_step": ([0-9]+).*/\1/p'`. Preserve both the CLI argument pattern and JSON spacing (`"optimizer_step": N`).

### Hugging Face Export (`src/axion/hf/`, `scripts/export_hf.py`, `scripts/publish_hf_checkpoint.sh`)
- Weight mapping from training `AxionModel` → HF `AxionForCausalLM`:
  - `embed.weight` → `model.embed_tokens.weight`, `norm.weight` → `model.norm.weight`, `lm_head.weight` → `lm_head.weight`
  - `layers.{i}.attn_norm.weight` → `model.layers.{i}.input_layernorm.weight`
  - `layers.{i}.attn.qkv.weight` → `model.layers.{i}.self_attn.qkv_proj.weight`
  - `layers.{i}.attn.proj.weight` → `model.layers.{i}.self_attn.o_proj.weight`
  - `layers.{i}.mlp_norm.weight` → `model.layers.{i}.post_attention_layernorm.weight`
  - `layers.{i}.mlp.fc.weight` → `model.layers.{i}.mlp.up_proj.weight`
  - `layers.{i}.mlp.proj.weight` → `model.layers.{i}.mlp.down_proj.weight`
  - For 24 layers untied, total expected tensors = **147** (`24 * 6 + 3`).
- `scripts/export_hf.py` strictly asserts the 16K SentencePiece tokenizer contract (`vocab_size=16384, bos_id=-1, eos_id=0, unk_id=1, pad_id=-1`), exports 3 sharded SafeTensors + custom HF modeling files (`trust_remote_code=True` required), and writes `axion_export_manifest.json` atomically as the completion sentinel checked by `publish_hf_checkpoint.sh`.
- Preserve **Transformers 4 & 5 dual compatibility** in `src/axion/hf/` (`self.use_cache = use_cache` after `super().__init__` in `configuration_axion.py`, `_MASK_ARGUMENTS` signature inspection in `modeling_axion.py`).

---

## 5. Critical Gotchas & Known Issues (Check Before Changing Code)

1. **Protect Active 1B Pretraining:** `macho-1b-finewebedu-20b` may be running under `systemd` across `oblivion`/`oblivion1`/`oblivion2`. Never modify its live config, checkpoints, corpus, or running processes unless explicitly asked.
2. **Known Gradient Multi-Scaling Bug (`src/axion/train_pipeline.py:128-156`):** In `pipeline_train_step`, rank 2 divides loss by `n_microbatches` (`1/M`), then rank 1 divides incoming grad by `n_microbatches` again (`1/M²`), and rank 0 divides a third time (`1/M³`). This is documented in `3B-8Node-WAN-Design.md` — **do not silently change it mid-run** on the live 1B job, and **do not copy it** into any new trainer.
3. **Unsynchronized Local Checkpoint Pruning (`src/axion/train_pipeline.py:242-244`):** Each rank prunes `checkpoints[:-keep]` locally without cross-rank commit coordination. A single stage failing to save can leave no common step across ranks.
4. **`tie_embeddings=True` Unsupported in Pipeline:** `StageModule` ignores `tie_embeddings` (stage 0 and stage 2 always hold separate tensors), whereas `params.py` deducts `lm_head` when `tie_embeddings=True`.
5. **Default Config & CLI Flag Traps:**
   - `scripts/run_week_training.py` defaults to legacy `--config configs/axion_1b_week.yaml` and `--token-target 586_000_000` — always pass `--config` and `--token-target` explicitly.
   - `scripts/train_tokenizer.py` takes `--out-dir` and `--prefix` (not `--model-prefix` as shown in `README.md`) and hardcodes `DATASET_PREFIX = "sample/10BT/"`.
   - `scripts/merge_ckpt.py` merges `--kind final` or `--kind relic-0-PQ` only (not periodic `step*` shards; use `scripts/export_hf.py` for periodic steps).
6. **Sync & Process-Cleanup Hazards:**
   - `scripts/sync_subhalo.sh` uses `rsync -az --delete` (excluding runtime dirs like `data/`, `output/`, `output/relics/`, `output/experiments/`).
   - `run_week_training.py --sync-data` rsyncs all of `data/` without `--delete` — avoid leaving stray large files or `.fineweb_shards` inside `data/`.
   - `launch_m1.sh`'s signal trap kills local SSH clients without allocating a remote TTY, so manual `Ctrl-C` outside `systemd` can leave remote `torchrun` processes running.
   - `scripts/run_experiments.py` deletes `output/relics/<run>` after each trial unless `--keep-relics` is passed, and `kill -9`s remote `axion.train_pipeline` processes on launch timeout.
7. **Big Rip Warmup Blind Spot:** `JsonlLogger.losses` is not repopulated from `metrics.jsonl` on resume, so the 3× trailing-median divergence guard only activates after 20 resumed steps (NaN/Inf guard is always active).
8. **Hardcoded Ops Paths vs. Configurable Library Code:** `systemd/axion-1b-pretrain.service` and `scripts/verify_cuda_stack.sh` reference `/home/lence/MyLabs-LLC/Axion`; `launch_m1.sh` / `setup_node.sh` default `UV` to `/home/lence/.local/bin/uv`. Keep `src/axion/` completely free of hardcoded machine-local paths.

---

## 6. Cluster Topology (`Subhalo-0`) & Commands

### Subhalo-0 Hosts

| Rank | Node Name | Hostname | Static IP | `AXION_IFACES` | Pipeline Stage |
|---|---|---|---|---|---|
| 0 | `macho0` | `oblivion` | `192.168.77.232` | `ens37` | Stage 0 (`embed` + first layers, master, MLflow) |
| 1 | `macho1` | `oblivion1` | `192.168.77.217` | `ens33` | Stage 1 (middle layers) |
| 2 | `macho2` | `oblivion2` | `192.168.77.156` | `ens35` | Stage 2 (last layers + `norm` + `lm_head` + loss) |

- Treat `oblivion`, `oblivion1`, and `oblivion2` as separate slow-link (1 GbE) nodes (`NCCL_IB_DISABLE=1`, explicit `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`).
- Default master ports: `29500` (`launch_m1.sh`), `29610` (`run_week_training.py`), `29630` (`axion-1b-pretrain.service`).
- Validate corpus metadata and tokenizer SHA-256 before synchronizing `data/` across nodes.

### Build, Test & Verification Commands

Use the repository-managed `uv` environment:

```bash
make install                                                # uv + Python 3.14, C++20/CUDA toolchain, Axino build
uv run pytest -q                                            # run test suite (all CPU-only)
uv run python -m py_compile scripts/*.py src/axion/*.py src/axion/hf/*.py
```

### Local Smokes & Operational Workflows

```bash
# Single-device 1M smoke
uv run -m axion.train_single --config configs/axion_1m.yaml --steps 2

# 3-rank local CPU pipeline smoke
CUDA_VISIBLE_DEVICES='' uv run torchrun --standalone --nproc-per-node=3 \
  -m axion.train_pipeline --config configs/axion_1m.yaml --steps 1

# 3-node cluster launch (inspect config & env vars before starting GPU work)
./scripts/launch_m1.sh configs/axion_1m.yaml

# Merge, evaluate, sample, and summarize a completed run
uv run scripts/merge_ckpt.py output/relics/<run> --config configs/axion_250m.yaml
uv run scripts/evaluate_relic.py output/relics/<run>/merged.pt --config configs/axion_250m.yaml --batches 4
uv run scripts/haloscope.py output/relics/<run>/merged.pt --config configs/axion_250m.yaml --prompt "The universe"
uv run scripts/rotation_curve.py output/runs/<run>

# Zero-shot benchmarks (pinned lm-eval)
uv run --with lm-eval==0.4.12 scripts/evaluate_benchmarks.py \
  --relic output/relics/<run>/merged.pt --config configs/axion_250m.yaml \
  --tokenizer data/tokenizer/axion16k.model --out output/reports/axion_250m_benchmarks.json

# Export a retained periodic distributed checkpoint to Hugging Face format
uv run --extra export scripts/export_hf.py \
  --run-name macho-1b-finewebedu-20b --step 36000 \
  --config configs/axion_1b.yaml --tokenizer data/tokenizer/axion16k.model
```

---

## 7. Axino — CUDA / C++20 Native Track (`cuda/`)

**Axino** (*"little axion"*) is an isolated **pure C++20 + CUDA** implementation of the Axion scaffold in namespace `axino` with **zero Python, zero PyTorch, and zero third-party ML libraries** — built directly on the CUDA Runtime API + cuBLAS (`nvcc -std=c++20`) targeting Ampere `sm_86` (RTX 3090).

### Implemented Rungs
- **Shared C++20 infrastructure:**
  - `cuda/include/cuda_check.cuh`: `CUDA_CHECK` error macro and device banner.
  - `cuda/include/data.hpp`: Pure C++20 POSIX `mmap` FineWeb-Edu reader (`TokenSource`) supporting Axion's `uint16` BPE memmaps and `uint8` byte streams, held-out validation tails, and deterministic `batch_for_step()` addressing matching `src/axion/data.py`.
  - `cuda/include/metrics.hpp`: `axino::JsonlLogger` + **Big Rip** guard (halts on NaN/Inf or >3× trailing 20-step median loss).
- **Rung 0 — `axino-1p` (`cuda/include/model_1p.cuh`, `cuda/src/{model_1p,train_single}.cu`, `cuda/include/{config,relic}.hpp`):** Single scalar GPU weight `w` (`1` `float`), fused MSE/grad reduction kernel, clipped SGD, atomic `AXINO1P` relic, supports synthetic or FineWeb-Edu `--data`.
- **Rung 1 — `axino-bigram` (`cuda/include/model_bigram.cuh`, `cuda/src/{model_bigram,train_bigram}.cu`):** `V × V` next-token LM with fused softmax + cross-entropy CUDA kernel, AdamW + global L2 clip + cosine LR, atomic `AXINOBG` relic, and built-in haloscope sampler.
  - `cuda/include/fp6.cuh`: Exact **OCP MXFP6** (`E2M3` weights, `E3M2` activations/gradients, block-32 `E8M0` scales, `4 × 6-bit = 3 bytes` warp-shuffle bit-packing, RNE + unbiased stochastic rounding, `AXINO_HAS_NATIVE_FP6_TC` seam for Blackwell `sm_100+`).
- **Rung 2 — `axino-1m` (`cuda/include/model_1m.cuh`, `cuda/src/{model_1m,train_1m}.cu`):** Full Axion-1M decoder (`2,229,888` params at `V=4096, d=128, L=6, H=4, d_ff=512, S=512`): pre-norm `RMSNorm`, **interleaved even/odd RoPE**, fused-QKV causal MHA, exact-erf **GELU** MLP, untied `embed`/`lm_head`, `misalignment_init`, `--precision fp6|bf16|fp32` (default `fp6` with physically bit-packed MXFP6 saved activations, BF16 attention matrices, BF16 Tensor Core `cublasGemmEx`, and ~5× smaller `AXINO6M` packed relics), AdamW + gradient accumulation (`1/M` single normalization) + warmup/cosine LR, and built-in haloscope sampler. Attention runs in fused FlashAttention-style FP32 kernels (no `[B,H,S,S]` buffers, `head_dim <= 128`). Training writes resumable `output/relics/<run>/ckpt-step*.axinock` checkpoints (weights + AdamW `m`/`v` + SR RNG + step; `--checkpoint-every`, `--resume`, checkpoint on SIGINT/SIGTERM and Big Rip), skips non-finite steps, rejects token IDs `>= vocab_size`, and logs `val_loss`/`val_ppl` into `metrics.jsonl`.
- **Dedicated 3-Target Optimized Inference Engines (Mandatory for Every Axino Model):**
  - Training always auto-exports all three target-tagged `AXINO6M` MXFP6 inference artifacts via `cuda/include/export_targets.hpp` (`targets/cuda/*-cuda.axino`, `targets/apple/*-apple.axino`, `targets/intel-cpu/*-intel-cpu.axino`):
  - **NVIDIA CUDA (`cuda/include/infer_cuda.cuh`, `cuda/infer/infer_cuda.cu`, `build/axino-infer-cuda`):** On-GPU KV cache + warp-shuffle (`__shfl_down_sync`) fused OCP MXFP6 `E2M3` register-dequantize GEMV (zero cuBLAS, ~3 MiB total VRAM for `axino-1m`).
  - **Apple Silicon GPU (`cuda/metal/axino.metal`, `cuda/metal/axino_metal.mm`, `build/axino-infer-apple`):** Pure Objective-C++20 + Metal Shading Language runtime with `simd_sum` 4-row-per-threadgroup fused MXFP6 `E2M3` GEMV and unified-memory on-GPU KV cache.
  - **Intel x86-64 Linux CPU (`cuda/include/infer_intel_cpu.hpp`, `cuda/infer/infer_intel_cpu.cpp`, `build/axino-infer-intel-cpu`):** Explicit `<immintrin.h>` AVX2 + FMA3 (`-mavx2 -mfma -mf16c -fopenmp`) fused MXFP6 `E2M3` GEMV (L1-resident 256-byte LUT + factored `E8M0` scale) + L3-resident KV cache.
- **CPU Trainer / Fallback (`cuda/include/cpu_models.hpp`, `cuda/src/{cpu_models,axino_cpu}.cpp`, `build/axino-cpu`):** Pure C++20 OpenMP + 4×4 register-tiled CPU trainer for all 3 rungs (`1p`, `bigram`, `1m`).
- **Quality Benchmark & `1M → 512M` Scaling Regression (`cuda/bench/axino_bench.cpp`, `cuda/include/{standard_candles,quality_probes,eval_sets,tokenizer_vocab}.hpp`, `scripts/prepare_eval_sets.py`, `cuda/SCALING_LADDER.md`, `cuda/scripts/run_scaling_ladder.sh`):** Pure C++20 zero-dependency benchmark (`build/axino-bench`) scoring every trained `*-intel-cpu.axino` on held-out FineWeb-Edu `val_ce`/`val_ppl`/`val_bpb`, 64 harder minimal-pair quality probes, greedy generation diversity, official BLiMP, and official ARC-Easy; also logs 32 Standard Candles, Intel AVX2+FMA3 CPU decode/prefill `tok/s` on 1 and 4 threads (`128` prefill + `256` decode, median of 3), TTFT, RAM, and composite CPU Pareto score across `1M → 512M` rungs and shallow/balanced/deep layer sweeps.
- **Tests (`cuda/tests/`):** `test_host.cpp`, `test_bench.cpp`, `test_cpu.cpp`, `test_1p.cu`, `test_bigram.cu`, `test_1m.cu`, `test_fp6.cu`, and `test_infer.cu` (8 test suites total).

### Build, Run & Test Commands (`cuda/`)

```bash
make -C cuda                 # Linux: compile CUDA + Intel CPU binaries | macOS: Apple Metal + CPU
make -C cuda infer           # compile optimized inference binaries for current OS
make -C cuda intel-cpu       # compile Intel x86-64 Linux AVX2+FMA3 inference binary
make -C cuda metal           # macOS only: compile Apple Silicon Metal inference binary (build/axino-infer-apple)
make -C cuda bench           # compile Standard Candles CPU benchmark (build/axino-bench)
make -C cuda test            # run all 8 test suites (host + bench + cpu + 1p + bigram + 1m + mxfp6 + 3-target infer)
make -C cuda test-cpu        # run CPU-only test suites (host + cpu, no GPU required)
make -C cuda run             # 100-step axino-1p GPU smoke
make -C cuda run-bigram      # 50-step axino-bigram synthetic GPU smoke
make -C cuda run-1m          # 20-step axino-1m MXFP6 synthetic GPU smoke
make -C cuda run-cpu         # 10-step axino-1m MXFP6 local CPU smoke
make -C cuda check-host      # run pure C++20 host tests via g++ (no nvcc required)
make -C cuda clean           # remove output/cuda/build/
```

### Guardrails for `cuda/`
- Keep `cuda/` strictly **pure C++20 + CUDA** (CUDA Runtime / cuBLAS / NCCL only; no Python bindings, no PyTorch/libtorch, no third-party ML libraries).
- Keep `cuda/` completely isolated from the active Python 1B run (`src/axion/`, `configs/`, `systemd/`).
- Every scaling step (1 param → bigram → transformer → NCCL P2P) must preserve exact CPU reference parity tests in `cuda/tests/`.
- **Mandatory 3-Target Inference Rule:** Every new Axino model must ship and export all three optimized inference targets: (1) **NVIDIA CUDA** (`axino-infer-cuda`, `*-cuda.axino`), (2) **Apple Silicon GPU / Metal** (`axino-infer-apple`, `*-apple.axino`), and (3) **Intel x86-64 Linux CPU / AVX2+FMA3** (`axino-infer-intel-cpu`, `*-intel-cpu.axino`).

---

## 8. Coding Style, Testing & Git Conventions

### Coding Style
- Python 3.12-compatible (`requires-python >= 3.11`), 4-space indentation, type annotations, and concise comments only where behavior is non-obvious.
- `snake_case` for functions/variables, `PascalCase` for classes, descriptive lowercase names for configs and run directories.
- Prefer existing helpers and pure PyTorch / `torch.distributed` patterns over new abstractions. Keep modules focused and readable.
- Record architecture, token counts, validation scores, and communication metrics for every substantial run.

### Testing Guidelines
- Organize tests by module (`tests/test_<module>.py`) and name tests `test_<behavior>`.
- Current test suite (9 files, 22 tests): `test_data.py`, `test_prepare_data.py`, `test_model.py`, `test_params.py`, `test_stages.py`, `test_training.py`, `test_run_week_training.py`, `test_export_hf.py` (uses `pytest.importorskip("transformers")`), `test_publish_hf_checkpoint.py` (uses PATH shims).
- **Known test coverage gaps to address when touching those areas:** no unit test for `scripts/merge_ckpt.py`, no numerical forward/backward parity test between `StageModule(0..2)` and unpartitioned `AxionModel`, and no multi-rank Gloo checkpoint save/resume smoke test inside `tests/`.
- Add focused regression coverage for data contracts, checkpoint recovery, distributed coordination, and metric/export changes. Run `uv run pytest -q` before committing.

### Commits & Pull Requests
- Use short, imperative commit subjects (e.g., `Fix corpus resume validation`, `Add 250M training config`). Keep commits focused.
- PRs should explain the change, list verification commands, state configuration/dataset assumptions, and include relevant MLflow run names or metric artifacts for training changes.
- Never commit datasets, checkpoints, secrets, local databases, or generated logs.
