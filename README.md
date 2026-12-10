# Goodput

**Distributed training fault-injection & checkpoint simulator**

An ML infrastructure simulator that measures **goodput** — the fraction of GPU-hours that produce useful, un-lost training progress — under injected worker failures, with and without fast incremental checkpointing.

Inspired by Meta’s Llama cluster interruption story and Google’s TPU “goodput” problem: at large GPU counts, hardware failure is routine, and a naive restart-from-scratch job wastes enormous compute.

Goodput here is the same ratio the [Llama 3 paper](https://arxiv.org/abs/2407.21783) calls *effective training time*: time spent on useful training over elapsed time. Meta reports above 90% for Llama 3, even though a 54-day snapshot of pre-training saw 419 unexpected interruptions.

## One-paragraph stack rationale

**PyTorch** (CPU-first, optional CUDA) provides a realistic DDP-style training loop without requiring a production cluster. **Multi-process workers** (local spawn + Docker Compose “nodes”) simulate sharded training so we can SIGKILL / hang / corrupt a worker mid-run. **pydantic-settings** keeps every knob env-driven. **JSON experiment configs + artifact reports** replace a database and frontend for MVP — the deliverable is measured goodput curves, not a SaaS UI. **CI runs on CPU with mock providers and tiny fixtures**; no weight downloads, no GPUs required for green PRs. Local laptop for development; **Google Colab** for optional GPU demos; cloud VMs only if multi-node timing fidelity becomes a stretch goal.

## Core loop

```
config → spawn N workers → train + periodic checkpoint
       → inject failure (kill / hang / bit-flip)
       → detect → restore → resume
       → emit goodput + ckpt latency + wasted GPU-hours report
```

## MVP metrics (must ship)

| Metric | Definition |
|--------|------------|
| **Goodput %** | useful compute time ÷ wall-clock time |
| **Checkpoint save time** | wall time to persist model + optimizer state |
| **Checkpoint restore time** | wall time from failure detect → resumed step |
| **Wasted GPU-hours** | (wall-clock − useful) × worker count, at each injected failure rate |

## What we intentionally skip (MVP)

- **No database** — results land in `artifacts/` as JSON/CSV.
- **No frontend / FastAPI serving** — CLI + report files; plot with `goodput-run --plot`.
- **No real datasets or PII** — synthetic toy tensors only.

See [`docs/mvp-spec.md`](docs/mvp-spec.md) and [`docs/vision.md`](docs/vision.md).

## Fresh clone (< 30 minutes)

Requires **Python 3.11+** (CI uses 3.11; local may use 3.12/3.13).

```bash
git clone https://github.com/cletusabumah/goodput.git
cd goodput
python3 -m venv .venv   # or: python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
cp .env.example .env
pytest -q
python -c "from goodput import __version__; print(__version__)"
```

Optional shell alias for weekly todos:

```bash
./scripts/setup-shell.sh
exec zsh
gdone who cletus
gdone status
```

## Plots

Goodput vs injected failure rate, one line per checkpoint mode (ticket 2.3):

```bash
pip install -e ".[viz]"
goodput-run --sweep experiments/sweep.yaml --plot
```

PNG lands at `artifacts/plots/goodput_vs_failure_rate.png` (gitignored). Full recipe: [`docs/testing.md`](docs/testing.md).

A whole sweep cell on this toy takes a few milliseconds, so one-time startup costs landed on whichever cell ran first in a process and could flip the naive-vs-incremental gap. The sweep therefore runs discarded warm-up cells for each mode, then runs every cell `repeats` times (5 in `experiments/sweep.yaml`) in a seeded random order, and `comparison.json` reports the median goodput with its min and max.

To check whether a gap holds up across seeds:

```bash
python scripts/seed_study.py --seeds 10
```

It runs the sweep once per seed, each in a fresh process, and prints for each failure rate the median gap, how many seeds had incremental ahead, and a split-half check: the median gaps over odd and even seeds must agree within 3 points.

## Latency table

Checkpoint save/restore time vs worker count (ticket 2.5):

```bash
goodput-run --latency experiments/latency.yaml
```

JSON/CSV plus a markdown table land at `artifacts/sweeps/latency-table/` (gitignored). Default CI uses local multiprocess, not Compose.

## Dollar impact

Public list `$/GPU-hr` × simulated cluster × **measured** goodput delta (ticket 3.3):

```bash
goodput-run --dollar experiments/dollar.yaml
```

Uses `artifacts/sweeps/phase2-sweep/comparison.json` when present; otherwise runs `experiments/sweep.yaml` first. JSON/CSV/markdown land at `artifacts/sweeps/dollar-impact/` (gitignored). The markdown labels the Lambda Cloud H100 list price as back-of-envelope, not a quote.

## Goodput vs worker count

Independent GPU failures make cluster interruptions more frequent as N grows (ticket 4.1):

```bash
goodput-run --scale experiments/scale.yaml
```

JSON/CSV plus a markdown write-up land at `artifacts/sweeps/goodput-vs-workers/` (gitignored). Optional PNG if matplotlib is installed. N is **simulated cluster size** (crash schedule ∝ N); it does not spawn N processes. Short write-up: [`docs/scale.md`](docs/scale.md).

## Reproducibility

Every `artifacts/reports/<run>/report.json` records `git_sha`, `config_hash` (training knobs), and `package_versions` (ticket 3.4). Two runs with the same seed must match loss within tolerance.

## Experiment tracker

Optional MLflow/WandB logging behind `Settings.tracker` (ticket 4.3). Default is `none`.

```bash
GOODPUT_TRACKER=mlflow goodput-run --config experiments/tracker.yaml
```

Without the SDK, a JSON run is written under `artifacts/mlflow/`. For a real local MLflow store: `pip install -e ".[tracker]"` (URI `file:./artifacts/mlruns`).

## DCP comparison

Side-by-side save/restore note vs `torch.distributed.checkpoint` (ticket 4.4) — not a DCP rewrite of training:

```bash
goodput-run --dcp-compare experiments/dcp-compare.yaml
```

Table: `artifacts/sweeps/dcp-compare/table.md`. Framing: [`docs/dcp-compare.md`](docs/dcp-compare.md).

## Colab GPU demo

Short single-process train on a Colab T4 (CPU if no GPU). Knobs match `experiments/colab.yaml` (ticket 4.2):

1. Open [`notebooks/colab_gpu_demo.ipynb`](notebooks/colab_gpu_demo.ipynb) in Colab.
2. **Runtime → Change runtime type → T4 GPU**.
3. Run all cells.

Local: `goodput-run --config experiments/colab.yaml` (CPU fallback without CUDA). Details: [`notebooks/README.md`](notebooks/README.md).

## Demo script

Regenerate the three main evaluation artifacts from committed YAML in one script (ticket 3.5):

```bash
source .venv/bin/activate
./scripts/portfolio-demo.sh
```

Dry-run (print commands only): `./scripts/portfolio-demo.sh --dry-run`

| Step | What it shows | Output |
|------|----------------|--------|
| Smoke train | Repro fields + finite loss | `artifacts/reports/ci-smoke/report.json` |
| Sweep (+ plot) | Goodput vs failure rate, naive vs incremental | `artifacts/sweeps/phase2-sweep/`, optional PNG |
| Latency | Ckpt save/restore vs worker count | `artifacts/sweeps/latency-table/table.md` |
| Dollar | Labeled $ estimate from measured Δgoodput | `artifacts/sweeps/dollar-impact/table.md` |

Caveats and a short demo script: [`docs/what_i_learned.md`](docs/what_i_learned.md) (§ Demo walkthrough). Architecture diagrams: [`docs/architecture.md`](docs/architecture.md).

## Compose cluster

Two CPU worker containers + a host SIGKILL script (ticket 2.4). Recipe: [`docker/README.md`](docker/README.md).

```bash
docker compose -f docker/compose.yaml up --build
./docker/kill-worker.sh
```

## Docs

Start here: [`docs/README.md`](docs/README.md) → [`docs/master-plan.md`](docs/master-plan.md).

## Status

**Phase 3 complete.** Phases 0–2 shipped kill → restore → goodput, fast-ckpt A/B chart, Compose demo, and latency table. Phase 3 adds hang/bitflip fault modes, a dollar narrative, a reproducibility pack, and `./scripts/portfolio-demo.sh` to regenerate the evaluation artifacts in one command.

Phase 4 stretch: goodput vs worker count (`--scale`), Colab notebook, tracker via `GOODPUT_TRACKER=mlflow`, DCP note via `--dcp-compare`. See [`docs/master-plan.md`](docs/master-plan.md).

## License

MIT License. This is a **public** repository. Copyright © 2026 **Cletus Abumah** (`cletusabumah`). See [`LICENSE`](LICENSE).
