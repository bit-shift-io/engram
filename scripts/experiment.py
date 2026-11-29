"""One readout experiment: validate config -> train (resumable) -> fixed eval suite -> one ledger row.

Usage: HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 .venv/bin/python scripts/experiment.py --config X --name N
           [--base configs/stage_b_answer.yaml] [--rationale "why"] [--ledger runs/readout] [--smoke]
           [--deadline 2026-11-30T08:00]

The experiment config is a full config (it may set init_from). It is validated (unknown keys, impossible
values) before anything else runs; the ledger records its diff vs --base. Everything goes under
<ledger>/<name>/: config.yaml (as trained), train/<ts>, state.json (finished stages, wall time).
Re-running resumes: finished stages are skipped, an interrupted training resumes from its latest
checkpoint, and a finished experiment is a no-op. Checkpoints keep final + best val only.
Eval suite (fixed): QA real/shuffled/zeroed at n=200 (as the text-QA control), cloze recall n=40, and the
base-model no-memory QA floor, computed once per QA n and cached as <ledger>/floor_n<N>.json.
A NaN loss stops training and records status `diverged` (no eval). Otherwise status is `done` when real
F1 beats the floor by >= 0.03 (noise at n=200), else `floor_failed`.
--deadline: refuse to start (status over_budget, exit 1, no ledger row) when steps x slowest ledger
step_secs + eval overhead would run past it. A finished experiment is still a no-op.
--smoke: tiny step counts and cached eval sizes (QA n=40), default ledger runs_smoke_readout/.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engram.config import load_config  # noqa: E402
from engram.eval.report import append_ledger, ledger_row, load_control_result, read_ledger  # noqa: E402

BASE = "configs/stage_b_answer.yaml"
CONTROL = "runs/text_qa_control.json"
QA_N = 200  # matches runs/text_qa_control.json
CLOZE_N = 40
# shrink steps / val sizes only; sample counts unchanged (data caches are keyed by them)
SMOKE = {"train": {"steps": 2, "val_interval": 2, "ckpt_interval": 2, "warmup_steps": 1,
                   "val_gen_samples": 2, "val_recall_samples": 2, "squad_cloze_val_max": 4},
         "eval_n": {"qa": 40, "cloze": 2}}  # QA n=40 is cached
# time-budget estimate: steps x slowest step_secs seen in the ledger (else Stage 3's ~16 s/step) + eval.
# Eval overheads: smoke measured ~580 s (no_memory_replay_v2 wall 590 s - 2 steps); full n=200 assumed.
DEFAULT_STEP_SECS = 16.0
EVAL_SECS = {"smoke": 600.0, "full": 2400.0}


def estimate_secs(steps: int, ledger_rows: list, smoke: bool) -> float:
    secs = [r["step_secs"] for r in ledger_rows if r.get("step_secs")]
    return steps * (max(secs) if secs else DEFAULT_STEP_SECS) + EVAL_SECS["smoke" if smoke else "full"]


def config_diff(cfg_path, base_path) -> dict:
    cfg, base = asdict(load_config(cfg_path)), asdict(load_config(base_path))
    return {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items() if v != base[k]}


def cached_floor(ledger_dir: Path, qa: dict) -> dict:
    """Base-model no-memory QA {n, em, f1}: taken from the first QA eval at this n, then read from cache."""
    f = Path(ledger_dir) / f"floor_n{qa['n']}.json"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"n": qa["n"], **qa["base_zero_shot"]}, indent=2))
    return json.loads(f.read_text())


def run_experiment(edir, ledger_dir, name: str, cfg_path, base_path, runners: dict, control: dict | None,
                   rationale: str = "", overrides: dict | None = None) -> str:
    """Returns the ledger status: done, floor_failed or diverged."""
    edir, ledger_dir = Path(edir), Path(ledger_dir)
    d = yaml.safe_load(Path(cfg_path).read_text()) or {}
    d.update({"run_dir": str(edir / "train"), "ckpt_retention": "final_best", **(overrides or {})})
    load_config(cfg_path, d)  # fail fast, before any directory or training
    diff = config_diff(cfg_path, base_path)
    edir.mkdir(parents=True, exist_ok=True)
    trained_cfg = edir / "config.yaml"
    trained_cfg.write_text(yaml.safe_dump(d))
    sf = edir / "state.json"
    state = json.loads(sf.read_text()) if sf.exists() else {"wall_s": 0.0}
    if "status" in state:
        return state["status"]

    def stage(key, *args):
        if key not in state:
            t0 = time.time()
            res = runners[key](edir, *args)
            state[key] = res
            state["wall_s"] += time.time() - t0
            sf.write_text(json.dumps(state, indent=2))
        return state[key]

    tr = stage("train", trained_cfg)
    if tr["diverged"]:
        row = ledger_row(name, diff, None, control, None, state["wall_s"], rationale, status="diverged")
    else:
        ev = stage("eval", tr["run"])
        row = ledger_row(name, diff, ev, control, cached_floor(ledger_dir, ev["qa"]), state["wall_s"], rationale)
    if not any(r["name"] == name for r in read_ledger(ledger_dir)):
        append_ledger(ledger_dir, row)
    state["status"] = row["status"]
    sf.write_text(json.dumps(state, indent=2))
    return row["status"]


# ---- real runners --------------------------------------------------------------------------------

def make_runners(eval_n: dict) -> dict:
    from fact_qa import _eval, _last_val
    from stage3b import _train_stage

    def train(edir, cfg_path):
        steps = yaml.safe_load(Path(cfg_path).read_text())["steps"]
        run = _train_stage(Path(cfg_path), edir / "train", steps)
        f = Path(run) / "diverged.json"
        return {"run": run, "diverged": json.loads(f.read_text()) if f.exists() else None}

    def evaluate(edir, run):
        return {"qa": _eval(run, "qa", eval_n.get("qa", QA_N)), "cloze": _eval(run, "cloze", eval_n.get("cloze", CLOZE_N)),
                "val": _last_val(run)}  # length_ratio / answer_recall for the ledger
    return {"train": train, "eval": evaluate}


def main(argv=None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default=BASE, help="config the ledger diff is taken against")
    ap.add_argument("--rationale", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--smoke", action="store_true", help="tiny steps, QA n=40, ledger runs_smoke_readout/")
    ap.add_argument("--deadline", default="", help="ISO time; refuse to start if the estimate runs past it")
    args = ap.parse_args(argv)
    ledger = Path(args.ledger or ("runs_smoke_readout" if args.smoke else "runs/readout"))
    sm = SMOKE if args.smoke else {}
    sf = ledger / args.name / "state.json"
    finished = sf.exists() and "status" in json.loads(sf.read_text())
    if args.deadline and not finished:
        steps = sm.get("train", {}).get("steps") or (yaml.safe_load(Path(args.config).read_text()) or {}).get("steps", 0)
        est = estimate_secs(steps, read_ledger(ledger), args.smoke)
        left = datetime.fromisoformat(args.deadline).timestamp() - time.time()
        if est > left:
            print(f"error: {args.name}: estimated {est / 60:.0f} min > {max(left, 0) / 60:.0f} min left "
                  f"before {args.deadline}; not started", file=sys.stderr)
            return "over_budget"
    try:
        status = run_experiment(ledger / args.name, ledger, args.name, args.config, args.base,
                                make_runners(sm.get("eval_n", {})), load_control_result(CONTROL),
                                args.rationale, sm.get("train"))
    except ValueError as e:
        if "config" not in str(e):
            raise
        print(f"error: {args.config}: {e}", file=sys.stderr)
        return "invalid_config"
    print("experiment:", args.name, status, "->", ledger / "ledger.md")
    return status


if __name__ == "__main__":
    sys.exit(0 if main() == "done" else 1)
