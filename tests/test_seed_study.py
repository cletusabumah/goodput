"""Split-half verdict in scripts/seed_study.py.

The verdict may only say PASS when both halves (odd and even seeds) exist and agree.
Missing halves used to count as agreement (flagged by Bugbot on PR #40).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def seed_study(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("seed_study", ROOT / "scripts" / "seed_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", tmp_path)
    return module


def _write_seed(module, seed: int, naive: float, incremental: float) -> None:
    rows = [
        {"ckpt_mode": "naive", "failure_rate": 0.5, "goodput": naive, "kill_at": 2},
        {"ckpt_mode": "incremental", "failure_rate": 0.5, "goodput": incremental, "kill_at": 2},
    ]
    path = module.seed_dir(seed) / "comparison.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(rows), encoding="utf-8")


def test_split_half_passes_when_both_halves_agree(seed_study) -> None:
    for seed in (1, 2, 3, 4):
        _write_seed(seed_study, seed, naive=0.50, incremental=0.51)

    table, records = seed_study.summarize([1, 2, 3, 4])

    assert "SPLIT-HALF CHECK: PASS" in table
    assert records[0]["split_half"] == "pass"


def test_split_half_fails_when_halves_disagree(seed_study) -> None:
    for seed in (1, 3):
        _write_seed(seed_study, seed, naive=0.50, incremental=0.60)
    for seed in (2, 4):
        _write_seed(seed_study, seed, naive=0.60, incremental=0.50)

    table, records = seed_study.summarize([1, 2, 3, 4])

    assert "SPLIT-HALF CHECK: FAIL" in table
    assert records[0]["split_half"] == "fail"


@pytest.mark.parametrize(
    ("seeds", "completed"),
    [
        ([1], [1]),  # --seeds 1: no even seeds at all
        ([1, 2, 3], [1, 3]),  # --aggregate-only with the even seed's output missing
    ],
)
def test_split_half_is_not_run_when_a_half_is_missing(seed_study, seeds, completed) -> None:
    for seed in completed:
        _write_seed(seed_study, seed, naive=0.50, incremental=0.51)

    table, records = seed_study.summarize(seeds)

    assert "SPLIT-HALF CHECK: NOT RUN" in table
    assert "PASS" not in table
    assert records[0]["split_half"] == "not run"
