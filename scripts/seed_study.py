#!/usr/bin/env python3
"""Seed study for the Phase 2 sweep: is the incremental-vs-naive goodput gap real?

Runs experiments/sweep.yaml once per seed (each in its own process; the sweep itself
does a discarded warm-up pass and `--repeats` shuffled repeats per cell), then reports,
for every failure rate:

  * median goodput per checkpoint mode,
  * the incremental-minus-naive gap in percentage points (median and range),
  * how many seeds had incremental ahead of naive,
  * whether both modes got the identical crash step in every seed,
  * a split-half check: the median gap over odd seeds vs even seeds. These should agree.
    (The first 10-seed study failed this badly: run order moved goodput by ~40 points.)
    If either half has no seeds, the check reports NOT RUN, never PASS.

Run it inside the environment where `pip install -e .` has been done (the same one
you use for goodput-run):

    python scripts/seed_study.py --seeds 10          # run + summarize (several minutes)
    python scripts/seed_study.py --seeds 10 --repeats 5
    python scripts/seed_study.py --aggregate-only    # re-summarize existing runs
    python scripts/seed_study.py --dry-run           # write the per-seed YAMLs, run nothing

Outputs land in artifacts/sweeps/seed-study/ (gitignored with the rest of artifacts/).

Design notes
  * The crash step is a deterministic schedule (kill_at_for_rate), so seeds change the
    data and weight init, not where the crash lands. What varies run to run is wall-clock
    timing, which is exactly the noise a goodput gap has to beat.
  * Mode order in the YAML alternates by seed (naive first on odd seeds, incremental first
    on even seeds). With repeats > 1 the sweep shuffles cell order anyway, so the odd/even
    split becomes a split-half consistency check instead of a pure order test.
  * Close other apps and stay plugged in while it runs; timing noise is the thing measured.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_YAML = ROOT / "experiments" / "sweep.yaml"
OUT = ROOT / "artifacts" / "sweeps" / "seed-study"


def seed_dir(seed: int) -> Path:
    return OUT / f"seed-{seed}"


def write_seed_yaml(seed: int, base_cfg: dict, repeats: int) -> Path:
    cfg = dict(base_cfg)
    modes = ["naive", "incremental"]
    if seed % 2 == 0:
        modes.reverse()
    cfg.update(
        name=f"seed-study-{seed}",
        seed=seed,
        ckpt_modes=modes,
        repeats=repeats,
        warmup=True,
        output_dir=str(seed_dir(seed).relative_to(ROOT)),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"seed-{seed}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def run_seed(seed: int, base_cfg: dict, repeats: int, dry_run: bool) -> None:
    cfg_path = write_seed_yaml(seed, base_cfg, repeats)
    cmd = [sys.executable, "-m", "goodput.cli", "--sweep", str(cfg_path)]
    print(f"[seed {seed}] {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)


def load_cells(seed: int) -> dict[tuple[str, float], dict]:
    path = seed_dir(seed) / "comparison.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(r["ckpt_mode"], float(r["failure_rate"])): r for r in rows}


def _fmt(value: float | None, signed: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _rates(values: list[float]) -> str:
    return ", ".join(f"{v:g}" for v in values)


def _split_half(odd: float | None, even: float | None, order_tol: float) -> str:
    """'pass' or 'fail' when both halves have seeds; 'not run' when either half is empty."""
    if odd is None or even is None:
        return "not run"
    return "fail" if abs(odd - even) > order_tol else "pass"


def summarize(seeds: list[int], order_tol: float = 3.0) -> tuple[str, list[dict]]:
    per_seed = {}
    for s in seeds:
        try:
            per_seed[s] = load_cells(s)
        except FileNotFoundError:
            print(f"[seed {s}] no comparison.json, skipping", file=sys.stderr)
    if not per_seed:
        raise SystemExit("no completed seeds found; run without --aggregate-only first")

    rates = sorted({rate for cells in per_seed.values() for (_, rate) in cells})
    records = []
    for rate in rates:
        naive, incr, gaps, same_schedule = [], [], [], True
        gaps_odd, gaps_even, spreads = [], [], []
        for seed, cells in per_seed.items():
            n, i = cells.get(("naive", rate)), cells.get(("incremental", rate))
            if n is None or i is None:
                continue
            naive.append(float(n["goodput"]))
            incr.append(float(i["goodput"]))
            gap = (float(i["goodput"]) - float(n["goodput"])) * 100.0
            gaps.append(gap)
            (gaps_odd if seed % 2 else gaps_even).append(gap)
            for c in (n, i):
                if c.get("goodput_min") is not None and c.get("goodput_max") is not None:
                    spreads.append((float(c["goodput_max"]) - float(c["goodput_min"])) * 100.0)
            same_schedule &= n.get("kill_at") == i.get("kill_at")
        if not gaps:
            continue
        gap_odd = statistics.median(gaps_odd) if gaps_odd else None
        gap_even = statistics.median(gaps_even) if gaps_even else None
        records.append(
            {
                "failure_rate": rate,
                "kill_at": next(
                    c[("naive", rate)].get("kill_at")
                    for c in per_seed.values()
                    if ("naive", rate) in c
                ),
                "n_seeds": len(gaps),
                "naive_median": statistics.median(naive),
                "incremental_median": statistics.median(incr),
                "gap_pp_median": statistics.median(gaps),
                "gap_pp_min": min(gaps),
                "gap_pp_max": max(gaps),
                "incremental_ahead": sum(g > 0 for g in gaps),
                "identical_crash_step": same_schedule,
                "gap_pp_odd_seeds": gap_odd,
                "gap_pp_even_seeds": gap_even,
                "split_half": _split_half(gap_odd, gap_even, order_tol),
                "within_cell_spread_pp_median": statistics.median(spreads) if spreads else None,
            }
        )

    lines = [
        "| crashes/step | crash step | seeds | naive goodput (median) "
        "| incremental goodput (median) | gap, pp (median) | gap range, pp "
        "| incremental ahead | same crash step | gap odd / even seeds, pp "
        "| within-cell spread, pp |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['failure_rate']:g} | {r['kill_at'] if r['kill_at'] is not None else 'none'} "
            f"| {r['n_seeds']} | {r['naive_median']:.3f} | {r['incremental_median']:.3f} "
            f"| {r['gap_pp_median']:+.2f} | {r['gap_pp_min']:+.2f} to {r['gap_pp_max']:+.2f} "
            f"| {r['incremental_ahead']}/{r['n_seeds']} "
            f"| {'yes' if r['identical_crash_step'] else 'NO'} "
            f"| {_fmt(r['gap_pp_odd_seeds'])} / {_fmt(r['gap_pp_even_seeds'])} "
            f"| {_fmt(r['within_cell_spread_pp_median'], signed=False)} |"
        )
    failures = [r["failure_rate"] for r in records if r["split_half"] == "fail"]
    not_run = [r["failure_rate"] for r in records if r["split_half"] == "not run"]
    if not records:
        verdict = "SPLIT-HALF CHECK: NOT RUN (no crash rate has results for both modes)."
    elif failures:
        verdict = (
            f"SPLIT-HALF CHECK: FAIL at crash rate(s) {_rates(failures)} (odd vs even seeds "
            f"differ by more than {order_tol:g} pp). The harness is still order- or "
            "state-dependent, so do not quote any gap from this table."
        )
        if not_run:
            verdict += f" Not checked at {_rates(not_run)}: one half has no seeds."
    elif not_run:
        verdict = (
            f"SPLIT-HALF CHECK: NOT RUN at crash rate(s) {_rates(not_run)}: there are no "
            "odd or no even seeds to compare. Run at least 2 seeds, and rerun any seed "
            "whose comparison.json is missing."
        )
    else:
        verdict = (
            "SPLIT-HALF CHECK: PASS (odd and even seeds agree within "
            f"{order_tol:g} pp at every rate)."
        )
    lines += [
        "",
        verdict,
        "",
        "Read it like this: a gap is only worth claiming where the range stays on one side of",
        "zero and incremental is ahead in (nearly) every seed. If the range straddles zero,",
        "the honest sentence is 'within timing noise'. The 0 crashes/step row has no crash, so",
        "it shows pure checkpoint overhead; it should be small and the same sign in every seed.",
    ]
    return "\n".join(lines), records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds, 1..N (default 10)")
    ap.add_argument(
        "--repeats", type=int, default=3, help="repeats per cell inside each sweep (default 3)"
    )
    ap.add_argument(
        "--order-tol", type=float, default=3.0, help="split-half tolerance in pp (default 3)"
    )
    ap.add_argument(
        "--aggregate-only", action="store_true", help="skip runs; summarize existing outputs"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="write per-seed YAMLs and print commands only"
    )
    args = ap.parse_args()

    seeds = list(range(1, args.seeds + 1))
    if not args.aggregate_only:
        base_cfg = yaml.safe_load(BASE_YAML.read_text(encoding="utf-8"))
        for s in seeds:
            run_seed(s, base_cfg, args.repeats, args.dry_run)
        if args.dry_run:
            return 0

    table, records = summarize(seeds, args.order_tol)
    print("\n" + table)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text(table + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT / 'summary.md'} and {OUT / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
