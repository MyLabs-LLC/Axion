#!/usr/bin/env python
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from axion.data import normalize_dataset_prefix

from _bootstrap import REPO_ROOT, load_repo_env, resolve_repo_path
from train_tokenizer import train_tokenizer


# Train-token budgets match cuda/scripts/run_scaling_ladder.sh:
# tokens = steps * micro_batch * n_microbatches * seq_len
RUNG_BUDGETS: dict[str, dict[str, int]] = {
    "1m": {"smoke": 2_064_384, "chinchilla": 20_348_928, "overtrain": 50_888_704, "supertrain": 101_744_640},
    "2m": {"smoke": 4_489_216, "chinchilla": 44_630_016, "overtrain": 111_509_504, "supertrain": 223_019_008},
    "4m": {"smoke": 8_519_680, "chinchilla": 84_606_976, "overtrain": 211_484_672, "supertrain": 422_969_344},
    "8m": {"smoke": 16_842_752, "chinchilla": 167_903_232, "overtrain": 419_692_544, "supertrain": 839_319_552},
    "16m": {"smoke": 31_129_600, "chinchilla": 310_771_712, "overtrain": 776_929_280, "supertrain": 1_553_793_024},
    "32m": {"smoke": 65_077_248, "chinchilla": 650_313_728, "overtrain": 1_625_817_088, "supertrain": 3_251_568_640},
    "64m": {"smoke": 128_516_096, "chinchilla": 1_284_833_280, "overtrain": 3_212_115_968, "supertrain": 6_424_166_400},
    "128m": {"smoke": 253_296_640, "chinchilla": 2_532_900_864, "overtrain": 6_332_153_856, "supertrain": 12_664_307_712},
    # 256M/512M corpora cover the longest depth-sweep variant at 65,536 tokens/step.
    "256m": {"smoke": 522_321_920, "chinchilla": 5_223_022_592, "overtrain": 13_057_589_248, "supertrain": 26_115_178_496},
    "512m": {"smoke": 1_044_512_768, "chinchilla": 10_444_931_072, "overtrain": 26_112_360_448, "supertrain": 52_224_786_432},
}
RUNG_ORDER = tuple(RUNG_BUDGETS)
REGIME_ORDER = ("smoke", "chinchilla", "overtrain", "supertrain")
ALL_REGIMES = ("chinchilla", "overtrain", "supertrain")
DEFAULT_VAL_TOKENS = 10_000_000
DATASET_PREFIX = "sample/100BT/"
SEED_CORPUS = Path("data/fineweb_edu_100M.bin")
SEED_META = Path("data/meta.json")


@contextmanager
def corpus_prep_lock() -> Iterator[None]:
    lock_path = REPO_ROOT / "data" / ".prepare_rung_corpora.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def close_memmap(array: np.memmap) -> None:
    mapping = getattr(array, "_mmap", None)
    if mapping is not None:
        mapping.close()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def selected_rungs(rung: str) -> list[str]:
    if rung == "all":
        return list(RUNG_ORDER)
    if rung not in RUNG_BUDGETS:
        raise ValueError(f"unknown rung: {rung}")
    return [rung]


def selected_regimes(regime: str) -> list[str]:
    if regime == "all":
        return list(ALL_REGIMES)
    if regime not in REGIME_ORDER:
        raise ValueError(f"unknown regime: {regime}")
    return [regime]


def master_paths(regime: str) -> tuple[Path, Path, Path]:
    stem = REPO_ROOT / "data" / f"fineweb_edu_master_{regime}_axion4k"
    return Path(f"{stem}.bin"), Path(f"{stem}.meta.json"), Path(f"{stem}.bin.progress.json")


def rung_paths(regime: str, rung: str) -> tuple[Path, Path]:
    directory = REPO_ROOT / "data" / "rungs" / regime
    return directory / f"{rung}.bin", directory / f"{rung}.meta.json"


def stored_dataset_prefix(path: Path) -> str | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    prefix = payload.get("dataset_prefix")
    return normalize_dataset_prefix(str(prefix)) if prefix else None


def corpus_ready(
    path: Path,
    meta_path: Path,
    tokens: int,
    train_tokens: int,
    val_tokens: int,
    dataset_prefix: str,
    master_train_tokens: int | None = None,
) -> bool:
    if not path.exists() or not meta_path.exists():
        return False
    if path.stat().st_size != tokens * np.dtype(np.uint16).itemsize:
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ready = (
        int(meta.get("tokens", -1)) == tokens
        and int(meta.get("train_tokens", -1)) == train_tokens
        and int(meta.get("val_tokens", -1)) == val_tokens
        and bool(meta.get("completed", True))
        and bool(str(meta.get("dataset_prefix", "")).strip())
        and normalize_dataset_prefix(str(meta.get("dataset_prefix", ""))) == dataset_prefix
    )
    if master_train_tokens is not None:
        ready = ready and int(meta.get("master_train_tokens", -1)) == master_train_tokens
    return ready


def seed_master_from_existing(
    master: Path,
    progress_path: Path,
    master_tokens: int,
    tokenizer_sha256: str,
    dataset_prefix: str,
) -> None:
    seed = resolve_repo_path(SEED_CORPUS)
    seed_meta_path = resolve_repo_path(SEED_META)
    assert seed is not None and seed_meta_path is not None
    if master.exists() or not seed.exists() or not seed_meta_path.exists():
        return
    seed_meta = json.loads(seed_meta_path.read_text(encoding="utf-8"))
    seed_tokens = int(seed_meta.get("tokens", 0))
    if seed_tokens <= 0 or seed.stat().st_size != seed_tokens * 2:
        return
    if seed_meta.get("tokenizer_sha256") != tokenizer_sha256:
        return
    seed_prefix = seed_meta.get("dataset_prefix")
    if not seed_prefix or normalize_dataset_prefix(str(seed_prefix)) != dataset_prefix:
        return
    if seed_tokens >= master_tokens or seed_tokens % 1_000_000:
        return

    print(f"seeding master corpus from {seed} ({seed_tokens:,} tokens)", flush=True)
    master.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(seed, master)
    write_json(
        progress_path,
        {
            "completed": False,
            "docs_seen": int(seed_meta.get("docs_seen", 0)),
            "dtype": "uint16",
            "out": str(master),
            "target_tokens": master_tokens,
            "dataset_prefix": seed_meta.get("dataset_prefix", dataset_prefix),
            "tokenizer": seed_meta.get("tokenizer", "data/tokenizer/axion4k.model"),
            "tokenizer_sha256": tokenizer_sha256,
            "tokens_written": seed_tokens,
        },
    )


def prepare_master(
    regime: str,
    train_tokens: int,
    val_tokens: int,
    tokenizer: Path,
    tokenizer_sha256: str,
    dataset_prefix: str,
) -> tuple[Path, Path]:
    master, meta_path, progress_path = master_paths(regime)
    total_tokens = train_tokens + val_tokens
    if corpus_ready(master, meta_path, total_tokens, train_tokens, val_tokens, dataset_prefix):
        print(f"master corpus already complete: {master}", flush=True)
        return master, meta_path

    seed_master_from_existing(master, progress_path, total_tokens, tokenizer_sha256, dataset_prefix)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "prepare_data.py"),
        "--tokens",
        str(total_tokens),
        "--train-tokens",
        str(train_tokens),
        "--val-tokens",
        str(val_tokens),
        "--dataset-prefix",
        dataset_prefix,
        "--out",
        str(master),
        "--tokenizer",
        str(tokenizer),
        "--meta",
        str(meta_path),
    ]
    meta_prefix = stored_dataset_prefix(meta_path)
    progress_prefix = stored_dataset_prefix(progress_path)
    # Prefer an in-progress rebuild over a stale completed meta from the previous sample.
    if progress_prefix == dataset_prefix and progress_path.exists():
        cmd.append("--resume")
    elif (meta_prefix and meta_prefix != dataset_prefix) or (
        progress_prefix and progress_prefix != dataset_prefix
    ):
        print(
            f"rebuilding {master}: stored prefix {meta_prefix or progress_prefix} != {dataset_prefix}",
            flush=True,
        )
        cmd.append("--force")
    elif progress_path.exists():
        cmd.append("--resume")
    print("preparing master corpus:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["completed"] = True
    meta["regime"] = regime
    write_json(meta_path, meta)
    return master, meta_path


def slice_rung(
    master: Path,
    master_train_tokens: int,
    rung: str,
    regime: str,
    train_tokens: int,
    val_tokens: int,
    master_meta: dict[str, object],
    dataset_prefix: str,
) -> None:
    out, meta_path = rung_paths(regime, rung)
    total_tokens = train_tokens + val_tokens
    if corpus_ready(
        out,
        meta_path,
        total_tokens,
        train_tokens,
        val_tokens,
        dataset_prefix,
        master_train_tokens,
    ):
        print(f"rung corpus already complete: {out}", flush=True)
        return

    print(
        f"slicing {rung} {regime}: train={train_tokens:,} val={val_tokens:,} -> {out}",
        flush=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    master_tokens = master_train_tokens + val_tokens
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    src = np.memmap(master, dtype=np.uint16, mode="r", shape=(master_tokens,))
    dst = np.memmap(tmp, dtype=np.uint16, mode="w+", shape=(total_tokens,))
    try:
        chunk = 8_000_000
        for start in range(0, train_tokens, chunk):
            end = min(train_tokens, start + chunk)
            dst[start:end] = src[start:end]
        dst[train_tokens:] = src[master_train_tokens:]
        dst.flush()
    finally:
        close_memmap(dst)
        close_memmap(src)
        del dst
        del src
    if not tmp.exists():
        raise FileNotFoundError(f"rung slice temp file disappeared before replace: {tmp}")
    tmp.replace(out)
    write_json(
        meta_path,
        {
            "completed": True,
            "dataset_prefix": master_meta.get("dataset_prefix", dataset_prefix),
            "dtype": "uint16",
            "master": str(master),
            "master_train_tokens": master_train_tokens,
            "regime": regime,
            "rung": rung,
            "source": master_meta.get("source", "HuggingFaceFW/fineweb-edu"),
            "tokenizer": master_meta.get("tokenizer"),
            "tokenizer_sha256": master_meta.get("tokenizer_sha256"),
            "tokenizer_vocab_size": master_meta.get("tokenizer_vocab_size", 4096),
            "tokens": total_tokens,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        },
    )


def main() -> None:
    load_repo_env()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--regime",
        choices=("smoke", "chinchilla", "overtrain", "supertrain", "all"),
        default="chinchilla",
    )
    parser.add_argument("--rung", default="all")
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    parser.add_argument("--tokenizer", default="data/tokenizer/axion4k.model")
    parser.add_argument("--dataset-prefix", default=DATASET_PREFIX)
    args = parser.parse_args()
    if args.val_tokens <= 0:
        raise ValueError("--val-tokens must be positive so every rung has a held-out tail")
    args.dataset_prefix = normalize_dataset_prefix(args.dataset_prefix)

    rungs = selected_rungs(args.rung)
    regimes = selected_regimes(args.regime)
    tokenizer = resolve_repo_path(args.tokenizer)
    assert tokenizer is not None
    if not tokenizer.exists():
        print(f"tokenizer missing at {tokenizer}; training it now", flush=True)
        train_tokenizer(tokenizer.parent)

    digest = hashlib.sha256()
    with tokenizer.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    tokenizer_sha256 = digest.hexdigest()

    with corpus_prep_lock():
        for regime in regimes:
            master_train = max(RUNG_BUDGETS[rung][regime] for rung in rungs)
            master, master_meta_path = prepare_master(
                regime,
                master_train,
                args.val_tokens,
                tokenizer,
                tokenizer_sha256,
                args.dataset_prefix,
            )
            master_meta = json.loads(master_meta_path.read_text(encoding="utf-8"))
            for rung in rungs:
                slice_rung(
                    master,
                    master_train,
                    rung,
                    regime,
                    RUNG_BUDGETS[rung][regime],
                    args.val_tokens,
                    master_meta,
                    args.dataset_prefix,
                )
                out, meta_path = rung_paths(regime, rung)
                print(f"ready {regime} {rung}: {out} meta={meta_path}", flush=True)


if __name__ == "__main__":
    main()
