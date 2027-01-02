from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from axion.data import normalize_dataset_prefix

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
_PREPARE_DATA = _SCRIPTS / "prepare_data.py"
_SPEC = importlib.util.spec_from_file_location("prepare_data", _PREPARE_DATA)
assert _SPEC is not None and _SPEC.loader is not None
prepare_data = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare_data)


def test_dataset_prefix_is_normalized() -> None:
    assert normalize_dataset_prefix("sample/100BT") == "sample/100BT/"
    assert normalize_dataset_prefix("sample/100BT/") == "sample/100BT/"


@pytest.mark.parametrize("prefix", ("/sample/100BT", "sample/../100BT"))
def test_dataset_prefix_rejects_unsafe_paths(prefix: str) -> None:
    with pytest.raises(ValueError, match="invalid dataset prefix"):
        normalize_dataset_prefix(prefix)


def test_rung_slice_replace_is_atomic(tmp_path, monkeypatch) -> None:
    import numpy as np

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("prepare_rung_corpora", scripts / "prepare_rung_corpora.py")
    assert spec is not None and spec.loader is not None
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)

    master = tmp_path / "master.bin"
    tokens = np.arange(30, dtype=np.uint16)
    tokens.tofile(master)
    out = tmp_path / "1m.bin"
    meta = tmp_path / "1m.meta.json"
    monkeypatch.setattr(prep, "rung_paths", lambda regime, rung: (out, meta))
    prep.slice_rung(
        master,
        20,
        "1m",
        "smoke",
        10,
        10,
        {"dataset_prefix": "sample/100BT/", "tokenizer_vocab_size": 4096},
        "sample/100BT/",
    )
    written = np.fromfile(out, dtype=np.uint16)
    assert written.tolist() == list(range(10)) + list(range(20, 30))
    assert not list(tmp_path.glob("*.tmp"))


def test_resume_chunk_stops_on_unaligned_completed_boundary() -> None:
    # Completed masters end at train+val, which is often not a 1M-token chunk boundary.
    resume_at = 2_542_900_864
    pos = 2_542_000_000
    assert prepare_data.next_prepare_chunk(pos, resume_at, 10_454_931_072, 1_000_000, 1_000_000) == 900_864
    assert prepare_data.next_prepare_chunk(resume_at, resume_at, 10_454_931_072, 1_000_000, 1_000_000) == 1_000_000
