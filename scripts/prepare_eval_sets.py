#!/usr/bin/env python
"""Download official BLiMP and ARC-Easy eval sets into data/evals/.

These files are evaluation-only. Do not mix them into training corpora.
The Axino C++ bench reads the compact JSONL written here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset

from _bootstrap import load_repo_env, resolve_repo_path

BLIMP_REPO = "nyu-mll/blimp"
ARC_REPO = "allenai/ai2_arc"
ARC_CONFIG = "ARC-Easy"
ARC_SPLIT = "test"
EXPECTED_BLIMP_UIDS = 67
# Official BLiMP has 67,000 pairs; 7 identical good/bad rows are dropped.
EXPECTED_BLIMP_PAIRS = 66_993
EXPECTED_ARC_EASY_TEST = 2_376


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def prepare_blimp(path: Path, *, force: bool) -> int:
    if not force and count_jsonl(path) == EXPECTED_BLIMP_PAIRS:
        print(f"BLiMP already prepared: {path} ({EXPECTED_BLIMP_PAIRS} pairs)")
        return EXPECTED_BLIMP_PAIRS

    configs = sorted(get_dataset_config_names(BLIMP_REPO))
    if len(configs) != EXPECTED_BLIMP_UIDS:
        raise RuntimeError(f"expected {EXPECTED_BLIMP_UIDS} BLiMP configs, found {len(configs)}")

    rows: list[dict[str, object]] = []
    for uid in configs:
        dataset = load_dataset(BLIMP_REPO, uid, split="train")
        if len(dataset) != 1000:
            raise RuntimeError(f"BLiMP {uid} expected 1000 pairs, found {len(dataset)}")
        for item in dataset:
            good = str(item["sentence_good"]).strip()
            bad = str(item["sentence_bad"]).strip()
            if not good or not bad:
                raise RuntimeError(f"empty BLiMP sentence in {uid}")
            if good == bad:
                continue
            rows.append(
                {
                    "uid": uid,
                    "field": str(item.get("field", "")),
                    "good": good,
                    "bad": bad,
                }
            )
    if len(rows) != EXPECTED_BLIMP_PAIRS:
        raise RuntimeError(f"expected {EXPECTED_BLIMP_PAIRS} BLiMP pairs, wrote {len(rows)}")
    write_jsonl(path, rows)
    print(f"Wrote {len(rows)} BLiMP pairs to {path}")
    return len(rows)


def prepare_arc_easy(path: Path, *, force: bool) -> int:
    if not force and count_jsonl(path) == EXPECTED_ARC_EASY_TEST:
        print(f"ARC-Easy already prepared: {path} ({EXPECTED_ARC_EASY_TEST} items)")
        return EXPECTED_ARC_EASY_TEST

    dataset = load_dataset(ARC_REPO, ARC_CONFIG, split=ARC_SPLIT)
    rows: list[dict[str, object]] = []
    for item in dataset:
        labels = [str(label) for label in item["choices"]["label"]]
        texts = [str(text) for text in item["choices"]["text"]]
        answer = str(item["answerKey"])
        question = str(item["question"]).strip()
        if not question or len(texts) < 2 or len(texts) != len(labels) or answer not in labels:
            raise RuntimeError(f"invalid ARC-Easy item {item.get('id')}")
        rows.append(
            {
                "id": str(item["id"]),
                "question": question,
                "choices": texts,
                "labels": labels,
                "answer": answer,
            }
        )
    if len(rows) != EXPECTED_ARC_EASY_TEST:
        raise RuntimeError(f"expected {EXPECTED_ARC_EASY_TEST} ARC-Easy test items, wrote {len(rows)}")
    write_jsonl(path, rows)
    print(f"Wrote {len(rows)} ARC-Easy test items to {path}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/evals")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    load_repo_env()
    out_dir = resolve_repo_path(args.out_dir)
    if out_dir is None:
        raise RuntimeError("failed to resolve --out-dir")
    prepare_blimp(out_dir / "blimp.jsonl", force=args.force)
    prepare_arc_easy(out_dir / "arc_easy.jsonl", force=args.force)


if __name__ == "__main__":
    main()
