import json
import sys
from pathlib import Path

import pytest

from engram.eval.report import ledger_markdown, ledger_row

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

# recorded from runs/fact_qa/stage_b/20261128-133729/eval (qa.json n=200, cloze_recall.json)
QA = {"k": 16, "n": 200, "seed": 0, "real": {"em": 0.105, "f1": 0.17562251637251639},
      "shuffled": {"em": 0.025, "f1": 0.0681031746031746}, "zeroed": {"em": 0.0, "f1": 0.010185198859111901},
      "base_zero_shot": {"em": 0.07, "f1": 0.1956873364934174}}
CLOZE = {"k": 16, "n": 40, "real": {"blanks": 196, "cloze_recall": 0.117, "aligned_recall": 0.04,
                                    "answer_loss": 2.5},
         "zeroed": {"blanks": 196, "cloze_recall": 0.03, "aligned_recall": 0.01, "answer_loss": 4.5},
         "shuffled": {"blanks": 196, "cloze_recall": 0.005, "aligned_recall": 0.0, "answer_loss": 5.3}}
CONTROL = {"n": 200, "em": 0.635, "f1": 0.6869166666666666}
FLOOR = {"n": 200, "em": 0.07, "f1": 0.1956873364934174}


def test_ledger_row_from_recorded_eval_fails_floor():
    r = ledger_row("stage-b", {"lr": 0.0003}, {"qa": QA, "cloze": CLOZE}, CONTROL, FLOOR,
                   wall_s=3600.0, rationale="baseline")
    assert r["status"] == "floor_failed" and r["floor_passed"] is False
    assert r["qa"]["real"]["f1"] == pytest.approx(0.1756, abs=1e-4)
    assert r["over_control_f1"] == pytest.approx(0.2557, abs=1e-4)
    assert r["cloze_recall"] == 0.117 and r["qa_n"] == 200 and r["config_diff"] == {"lr": 0.0003}


def test_floor_needs_a_gap_of_at_least_noise_level():
    qa = {**QA, "real": {"em": 0.2, "f1": FLOOR["f1"] + 0.02}}
    assert ledger_row("a", {}, {"qa": qa, "cloze": CLOZE}, CONTROL, FLOOR, 1.0)["status"] == "floor_failed"
    qa = {**QA, "real": {"em": 0.2, "f1": FLOOR["f1"] + 0.031}}
    assert ledger_row("a", {}, {"qa": qa, "cloze": CLOZE}, CONTROL, FLOOR, 1.0)["status"] == "done"


def test_diverged_row_has_no_eval():
    r = ledger_row("x", {}, None, CONTROL, None, 12.0, status="diverged")
    assert r["status"] == "diverged" and r["qa"] is None and r["floor_passed"] is None


def test_ledger_markdown_snapshot():
    rows = [ledger_row("stage-b", {"lr": 0.0003}, {"qa": QA, "cloze": CLOZE}, CONTROL, FLOOR, 3600.0, "baseline"),
            ledger_row("nan", {"lr": 1.0}, None, CONTROL, None, 30.0, "too hot", status="diverged")]
    assert ledger_markdown(rows) == "\n".join([
        "# Readout ledger", "",
        "QA EM/F1 real / shuffled / zeroed. Floor: base model without memory; pass = real F1 >= floor F1 + 0.03.",
        "",
        "| name | config diff | QA n | real EM/F1 | shuffled EM/F1 | zeroed EM/F1 | ÷ control F1 | floor F1 | floor pass "
        "| cloze recall | length ratio | answer recall | no-memory KL | step time | wall time | status | rationale |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        "| stage-b | lr=0.0003 | 200 | 0.105/0.176 | 0.025/0.068 | 0.000/0.010 | 0.256 | 0.196 | FAIL | 0.117 "
        "| - | - | - | - | 1.00 h | floor_failed | baseline |",
        "| nan | lr=1.0 | - | - | - | - | - | - | - | - | - | - | - | - | 0.01 h | diverged | too hot |"])


import experiment  # noqa: E402


def _cfg(tmp_path, text, name="exp.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def _runners(calls, qa=QA, diverge=False, interrupt=None):
    def train(edir, cfg_path):
        calls.append("train")
        if interrupt and interrupt.pop():
            raise KeyboardInterrupt
        return {"run": str(edir / "train" / "ts"),
                "diverged": {"step": 3, "reason": "non-finite train loss nan"} if diverge else None}

    def evaluate(edir, run):
        calls.append("eval")
        return {"qa": qa, "cloze": CLOZE}
    return {"train": train, "eval": evaluate}


def _run(tmp_path, calls, cfg="lr: 0.001\n", **kw):
    base = _cfg(tmp_path, "lr: 0.0003\n", "base.yaml")
    return experiment.run_experiment(tmp_path / "exp", tmp_path / "ledger", "e1", _cfg(tmp_path, cfg), base,
                                     _runners(calls, **kw), CONTROL, rationale="try lr")


def test_experiment_runs_end_to_end_and_appends_one_row(tmp_path):
    calls = []
    assert _run(tmp_path, calls) == "floor_failed"
    assert calls == ["train", "eval"]
    rows = [json.loads(l) for l in (tmp_path / "ledger" / "ledger.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["config_diff"] == {"lr": 0.001} and rows[0]["rationale"] == "try lr"
    assert rows[0]["floor_f1"] == QA["base_zero_shot"]["f1"]
    assert "| e1 |" in (tmp_path / "ledger" / "ledger.md").read_text()


def test_rerunning_finished_experiment_is_a_no_op(tmp_path):
    calls = []
    _run(tmp_path, calls)
    calls.clear()
    assert _run(tmp_path, calls) == "floor_failed"
    assert calls == []
    assert len((tmp_path / "ledger" / "ledger.jsonl").read_text().splitlines()) == 1


def test_interrupted_experiment_resumes_and_writes_one_row(tmp_path):
    calls, interrupt = [], [False, True]
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, calls, interrupt=interrupt)
    assert not (tmp_path / "ledger" / "ledger.jsonl").exists()
    assert _run(tmp_path, calls, interrupt=interrupt) == "floor_failed"
    assert calls == ["train", "train", "eval"]
    assert len((tmp_path / "ledger" / "ledger.jsonl").read_text().splitlines()) == 1


def test_invalid_config_fails_before_training(tmp_path):
    calls = []
    with pytest.raises(ValueError, match="cloze_ratio=2.0 outside"):
        _run(tmp_path, calls, cfg="cloze_ratio: 2.0\n")
    with pytest.raises(ValueError, match="Unknown config fields: lrr"):
        _run(tmp_path, calls, cfg="lrr: 1\n")
    assert calls == []


def test_diverged_training_records_diverged_row_without_eval(tmp_path):
    calls = []
    assert _run(tmp_path, calls, diverge=True) == "diverged"
    assert calls == ["train"]
    row = json.loads((tmp_path / "ledger" / "ledger.jsonl").read_text())
    assert row["status"] == "diverged" and row["qa"] is None


def test_floor_is_computed_once_and_cached(tmp_path):
    _run(tmp_path, [])
    better = {**QA, "base_zero_shot": {"em": 0.0, "f1": 0.0}}
    experiment.run_experiment(tmp_path / "exp2", tmp_path / "ledger", "e2", _cfg(tmp_path, "lr: 0.002\n"),
                              tmp_path / "base.yaml", _runners([], qa=better), CONTROL)
    rows = [json.loads(l) for l in (tmp_path / "ledger" / "ledger.jsonl").read_text().splitlines()]
    assert rows[1]["floor_f1"] == QA["base_zero_shot"]["f1"]


def test_main_rejects_invalid_config_in_seconds_with_clear_message(tmp_path, capsys):
    import time
    t0 = time.time()
    assert experiment.main(["--config", str(_cfg(tmp_path, "answer_ratio: -0.1\n")), "--name", "bad"]) \
        == "invalid_config"
    assert time.time() - t0 < 5
    assert "answer_ratio=-0.1 outside [0, 1]" in capsys.readouterr().err
    assert not Path("runs/readout/bad").exists()


@pytest.mark.slow
def test_real_smoke_run_records_floor_failure(tmp_path):
    """Untrained memory (no init_from) on a 2-step smoke run cannot beat the base-model floor."""
    cfg = _cfg(tmp_path, Path("configs/stage_b_answer.yaml").read_text())
    status = experiment.main(["--config", str(cfg), "--name", "smoke", "--smoke", "--ledger", str(tmp_path / "l"),
                              "--rationale", "gate-fail path"])
    assert status == "floor_failed"
    rows = [json.loads(l) for l in (tmp_path / "l" / "ledger.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["status"] == "floor_failed" and rows[0]["qa_n"] == 40
    assert rows[0]["floor_passed"] is False and (tmp_path / "l" / "floor_n40.json").exists()


def _fake_clock(monkeypatch, iso):
    from datetime import datetime
    monkeypatch.setattr(experiment.time, "time", lambda: datetime.fromisoformat(iso).timestamp())


def test_deadline_refuses_experiment_whose_estimate_exceeds_remaining_budget(tmp_path, monkeypatch, capsys):
    led = tmp_path / "l"
    led.mkdir()
    (led / "ledger.jsonl").write_text(json.dumps({"name": "old", "step_secs": 10.0}) + "\n")
    cfg = _cfg(tmp_path, Path("configs/readout/base.yaml").read_text())  # 500 steps x 10 s + eval > 1 h
    _fake_clock(monkeypatch, "2026-11-29T10:00:00")
    status = experiment.main(["--config", str(cfg), "--name", "late", "--ledger", str(led),
                              "--base", "configs/readout/base.yaml", "--deadline", "2026-11-29T11:00:00"])
    assert status == "over_budget"
    assert "estimated" in capsys.readouterr().err
    assert not (led / "late").exists()


def test_estimate_uses_slowest_ledger_step_time_plus_eval():
    rows = [{"step_secs": 6.0}, {"step_secs": None}, {"step_secs": 9.0}]
    assert experiment.estimate_secs(100, rows, smoke=False) == 100 * 9.0 + experiment.EVAL_SECS["full"]
    assert experiment.estimate_secs(2, [], smoke=True) == 2 * experiment.DEFAULT_STEP_SECS + experiment.EVAL_SECS["smoke"]


def test_deadline_does_not_block_finished_experiment(tmp_path, monkeypatch):
    led = tmp_path / "l"
    (led / "done1").mkdir(parents=True)
    (led / "done1" / "state.json").write_text(json.dumps({"wall_s": 1.0, "status": "done"}))
    cfg = _cfg(tmp_path, Path("configs/readout/base.yaml").read_text())
    _fake_clock(monkeypatch, "2026-11-29T10:00:00")
    monkeypatch.setattr(experiment, "make_runners", lambda eval_n: {})
    monkeypatch.setattr(experiment, "load_control_result", lambda p: CONTROL)
    assert experiment.main(["--config", str(cfg), "--name", "done1", "--ledger", str(led),
                            "--base", "configs/readout/base.yaml", "--deadline", "2026-11-29T10:00:01"]) == "done"
