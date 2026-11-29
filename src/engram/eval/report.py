"""Write eval results and render markdown comparison tables."""

import json
from pathlib import Path


def write_run_report(run_dir, result: dict) -> Path:
    d = Path(run_dir) / "eval"
    d.mkdir(exist_ok=True)
    (d / "reconstruction.json").write_text(json.dumps(result, indent=2))
    (d / "reconstruction.md").write_text(markdown_table([result]) + "\n")
    return d / "reconstruction.json"


def markdown_table(results: list[dict]) -> str:
    rows = ["| K | compression | real acc | zeroed acc | shuffled acc | real ROUGE-L | zeroed ROUGE-L | shuffled ROUGE-L |",
            "|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: r["k"]):
        acc = [f"{r[c]['token_accuracy']:.3f}" for c in ("real", "zeroed", "shuffled")]
        rl = [f"{r[c]['rouge_l']:.3f}" for c in ("real", "zeroed", "shuffled")]
        rows.append(f"| {r['k']} | {r['compression_ratio']:g}x | " + " | ".join(acc + rl) + " |")
    return "\n".join(rows)


def load_results(run_dirs) -> list[dict]:
    return [json.loads((Path(d) / "eval" / "reconstruction.json").read_text()) for d in run_dirs]


def load_control_result(path) -> dict | None:
    """Cached text-QA control result ({n, em, f1}), or None if it has not been run."""
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


# Stage 2 accepted run (runs/20261125-163535): name -> (baseline, lowest ok, highest ok)
STAGE2_GATES = {
    "full_gap": (1.0, 0.9, None),  # zeroed - real <full> val loss, nats
    "terse_article_ratio": (0.10, 0.05, 0.15),
    "full_article_ratio": (0.91, 0.80, 1.05),
    "terse_rouge_l": (0.184, 0.164, None),
}
# SQuAD dev <full> reconstruction (engram.eval.recall), checked only when the row has them.
# Baseline = K=16 Stage 2 (runs/20261125-163535/eval/recall.json, n=40); bands are unreviewed:
# a joint stage that trains <full> on SQuAD paragraphs should beat the untrained baseline.
SQUAD_GATES = {
    # generated / reference <full> length; floor catches collapse (Stage 3 gave ~0.02)
    # without flagging K=16 Stage 2's healthy 0.50
    "squad_full_length_ratio": (0.50, 0.40, 1.30),
    # gold answer appears in the <full> output; floor allows a ~5-point drop below
    # the 0.25 recall gate the joint stage only runs after passing
    "answer_recall": (0.075, 0.20, None),
}
K32_THRESHOLD = 0.5  # memory F1 / text-QA control F1 below this -> run a K=32 arm


def stage3_gates(row: dict, control: dict | None) -> dict:
    """row: a Stage 3 validation row (full_gap, density metrics, qa_real_f1). Flags metrics outside
    the Stage 2 band and recommends K=32 when memory F1 / control F1 < 0.5 (None: no control)."""
    regressions = []
    for name, (_, lo, hi) in {**STAGE2_GATES, **SQUAD_GATES}.items():
        v = row.get(name)
        if v is None and name in SQUAD_GATES:
            continue
        if v is None or (lo is not None and v < lo) or (hi is not None and v > hi):
            regressions.append(name)
    ratio = None
    if control and control.get("f1") and row.get("qa_real_f1") is not None:
        ratio = round(row["qa_real_f1"] / control["f1"], 6)
    return {"metrics": {k: row.get(k) for k in [*STAGE2_GATES, *SQUAD_GATES, "qa_real_f1"]},
            "regressions": regressions, "memory_over_control_f1": ratio,
            "recommend_k32": None if ratio is None else ratio < K32_THRESHOLD}


def stage3_markdown(g: dict) -> str:
    rows = ["| metric | Stage 3 | Stage 2 | ok range | status |", "|---|---|---|---|---|"]
    for name, (base, lo, hi) in {**STAGE2_GATES, **SQUAD_GATES}.items():
        v = g["metrics"].get(name)
        rng = f"{lo if lo is not None else '-inf'} .. {hi if hi is not None else 'inf'}"
        status = "REGRESSION" if name in g["regressions"] else "ok"
        rows.append(f"| {name} | {'n/a' if v is None else f'{v:.3f}'} | {base} | {rng} | {status} |")
    r = g["memory_over_control_f1"]
    if r is None:
        rows.append("\nmemory ÷ control F1: n/a (text-QA control not run)")
    else:
        rec = "recommend a K=32 arm" if g["recommend_k32"] else "keep K=16 (no K=32 arm)"
        rows.append(f"\nmemory ÷ control F1: {r:.3f} (threshold {K32_THRESHOLD}) -> {rec}")
    return "\n".join(rows)


RECALL_GATE = 0.25  # Stage 3b: warm-up answer recall on 40 SQuAD dev paragraphs (DECISIONS Q2)


def recall_gate(recall: dict, threshold: float = RECALL_GATE) -> dict:
    """recall: engram.eval.recall result. Passed when answer recall >= threshold."""
    passed = recall["answer_recall"] >= threshold
    reason = (f"answer recall {recall['answer_recall']:.3f} >= {threshold}" if passed else
              f"answer recall {recall['answer_recall']:.3f} < {threshold}: the K=32 warm-up memory does "
              "not keep enough of the paragraph to answer from; stopping before the joint stage")
    return {**recall, "threshold": threshold, "passed": passed, "reason": reason}


def recall_gate_markdown(g: dict) -> str:
    return "\n".join([
        "# Stage 3b recall gate", "",
        f"- K={g['k']}, n={g['n']} SQuAD dev paragraphs",
        f"- answer recall: {g['answer_recall']:.3f} (threshold {g['threshold']})",
        f"- recon token F1: {g['recon_token_f1']:.3f}, length ratio: {g['length_ratio']:.3f}",
        f"- {'PASS' if g['passed'] else 'FAIL'}: {g['reason']}"])


def stage3b_final(qa: dict, recall: dict, density: dict, val: dict, control: dict | None) -> dict:
    """Final Stage 3b summary: memory QA real/shuffled/zeroed, control F1 and ratio, answer recall,
    regression gates (Stage 2 bands + SQuAD <full>) over the final evals and last val row."""
    row = {**val, **{k: density.get(k) for k in ("terse_article_ratio", "full_article_ratio", "terse_rouge_l")},
           "answer_recall": recall["answer_recall"], "squad_full_length_ratio": recall["length_ratio"],
           "qa_real_f1": qa["real"]["f1"]}
    g = stage3_gates(row, control)
    return {"qa": {c: qa[c] for c in ("real", "shuffled", "zeroed")}, "qa_n": qa["n"],
            "control_f1": control.get("f1") if control else None, "answer_recall": recall["answer_recall"],
            **g}


def stage3b_final_markdown(s: dict) -> str:
    rows = ["# Stage 3b final summary", "", "| memory | EM | F1 |", "|---|---|---|"]
    rows += [f"| {c} | {s['qa'][c]['em']:.3f} | {s['qa'][c]['f1']:.3f} |" for c in ("real", "shuffled", "zeroed")]
    ctrl = "n/a" if s["control_f1"] is None else f"{s['control_f1']:.3f}"
    rows += ["", f"text-QA control F1: {ctrl} (QA n={s['qa_n']})",
             f"answer recall: {s['answer_recall']:.3f}", "", stage3_markdown(s)]
    return "\n".join(rows)


# ---- fact-objective pipeline (scripts/fact_objective.py) ----------------------------------------

FACT_RECALL_PASS = 0.15
# Measured earlier; hardcoded. ROUGE-L tuples are (real, shuffled, zeroed).
FACT_BASELINES = {
    # runs/20261125-090655 (K=16 Stage 1); answer recall not measured for this run
    "K=16 Stage 1": {"answer_recall": None, "recon_token_f1": None,
                     "wikitext": (0.226, 0.164, 0.051), "squad": (0.141, 0.103, 0.037)},
    # runs/k32_wikionly/20261126-164326 (K=32 WikiText-only)
    "K=32 WikiText-only": {"answer_recall": 0.050, "recon_token_f1": 0.195,
                           "wikitext": (0.163, 0.136, 0.001), "squad": (0.109, 0.077, 0.000)},
}
FACT_STAGE2_RECALL = 0.075  # K=16 Stage 2 (runs/20261125-163535/eval/recall.json, n=40)


def fact_arm(k: int, run: str, ev: dict) -> dict:
    """ev: {recall: evaluate_recall result, wikitext/squad: evaluate_reconstruction results}.
    Pass = answer_recall >= 0.15 and real ROUGE-L > shuffled ROUGE-L on WikiText val."""
    rc = ev["recall"]["answer_recall"]
    real, shuf = ev["wikitext"]["real"]["rouge_l"], ev["wikitext"]["shuffled"]["rouge_l"]
    reasons = []
    if rc < FACT_RECALL_PASS:
        reasons.append(f"answer recall {rc:.3f} < {FACT_RECALL_PASS}")
    if not real > shuf:
        reasons.append(f"WikiText ROUGE-L real {real:.3f} <= shuffled {shuf:.3f}")
    rouge = {s: tuple(ev[s][c]["rouge_l"] for c in ("real", "shuffled", "zeroed")) for s in ("wikitext", "squad")}
    return {"k": k, "run": run, "answer_recall": rc, "recon_token_f1": ev["recall"]["recon_token_f1"],
            **rouge, "passed": not reasons, "reason": "; ".join(reasons)}


def fact_summary_markdown(arms: list[dict]) -> str:
    rows = ["# Fact objective summary", "",
            f"Pass: answer recall >= {FACT_RECALL_PASS} and WikiText real ROUGE-L > shuffled.", "",
            "| run | answer recall | recon F1 | WikiText ROUGE-L real/shuf/zero | SQuAD ROUGE-L real/shuf/zero | pass |",
            "|---|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    t = lambda r: " / ".join(f"{v:.3f}" for v in r)  # noqa: E731
    for name, b in FACT_BASELINES.items():
        rows.append(f"| {name} (baseline) | {f(b['answer_recall'])} | {f(b['recon_token_f1'])} | "
                    f"{t(b['wikitext'])} | {t(b['squad'])} | - |")
    for a in arms:
        status = "PASS" if a["passed"] else f"FAIL ({a['reason']})"
        rows.append(f"| fact K={a['k']} ({a['run']}) | {f(a['answer_recall'])} | {f(a['recon_token_f1'])} | "
                    f"{t(a['wikitext'])} | {t(a['squad'])} | {status} |")
    rows += ["", f"K=16 Stage 2 answer recall (reference): {FACT_STAGE2_RECALL:.3f}. "
             "Baselines: runs/20261125-090655 (K=16 Stage 1), runs/k32_wikionly/20261126-164326 (K=32)."]
    return "\n".join(rows)


# ---- SQuAD cloze pipeline (scripts/squad_cloze.py) ----------------------------------------------

SQUAD_CLOZE_RECALL_PASS = 0.15
SQUAD_CLOZE_GAP_PASS = 1.0  # nats: zeroed answer loss - real answer loss on the cloze recall eval
BASELINE_RUN = "runs/fact_objective/k16/20261126-212058"
BASELINE_RECALL = 0.075  # runs/fact_objective/summary.json, K=16 arm


def baseline_row(base_dir: str = BASELINE_RUN, recall: float = BASELINE_RECALL) -> dict:
    """Fact K=16 ckpt-3000: answer recall and the cloze recall eval read from its run dir."""
    cl = json.loads((Path(base_dir) / "eval" / "cloze_recall.json").read_text())
    return {"run": base_dir, "answer_recall": recall, "cloze": cl}


def squad_cloze_summary(run: str, recall: dict, cloze: dict, early_stop: dict | None,
                        baseline: dict | None) -> dict:
    """Pass = answer recall >= 0.15 AND cloze real beats zeroed answer loss by >= 1 nat; each
    condition is reported separately."""
    rc = recall["answer_recall"]
    gap = cloze["zeroed"]["answer_loss"] - cloze["real"]["answer_loss"]
    conds = {"answer_recall": {"value": rc, "threshold": SQUAD_CLOZE_RECALL_PASS,
                               "passed": rc >= SQUAD_CLOZE_RECALL_PASS},
             "cloze_gap": {"value": gap, "threshold": SQUAD_CLOZE_GAP_PASS,
                           "passed": gap >= SQUAD_CLOZE_GAP_PASS}}
    return {"run": run, "answer_recall": rc, "cloze": {c: cloze[c] for c in ("real", "shuffled", "zeroed")},
            "cloze_n": cloze["n"], "conditions": conds, "passed": all(c["passed"] for c in conds.values()),
            "stopped_early": early_stop is not None, "stop_reason": early_stop["reason"] if early_stop else "",
            "baseline": baseline}


def squad_cloze_markdown(s: dict) -> str:
    c = s["conditions"]
    mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    rows = ["# SQuAD cloze summary", "",
            f"- answer recall >= {c['answer_recall']['threshold']}: {mark(c['answer_recall']['passed'])} "
            f"({c['answer_recall']['value']:.3f})",
            f"- cloze real beats zeroed answer loss by >= {c['cloze_gap']['threshold']} nat: "
            f"{mark(c['cloze_gap']['passed'])} ({c['cloze_gap']['value']:.2f})",
            f"- overall: {mark(s['passed'])}",
            f"- stop reason: {s['stop_reason'] or 'ran all steps'}", "",
            "| run | answer recall | cloze loss real/shuf/zero | cloze recall (aligned) real/shuf/zero |",
            "|---|---|---|---|"]

    def row(name, rc, cl):
        loss = " / ".join(f"{cl[k]['answer_loss']:.2f}" for k in ("real", "shuffled", "zeroed"))
        if "hits" in cl["real"]:  # old output: raw hit counts
            hits = " / ".join(str(cl[k]["hits"]) for k in ("real", "shuffled", "zeroed")) + f" of {cl['n']}"
        else:
            hits = " / ".join(f"{cl[k]['cloze_recall']:.2f} ({cl[k]['aligned_recall']:.2f})"
                              for k in ("real", "shuffled", "zeroed"))
        return f"| {name} | {rc:.3f} | {loss} | {hits} |"
    b = s.get("baseline")
    if b:
        rows.append(row(f"fact K=16 ckpt-3000 baseline ({b['run']})", b["answer_recall"], b["cloze"]))
    rows.append(row(f"squad cloze ({s['run']})", s["answer_recall"], {**s["cloze"], "n": s["cloze_n"]}))
    return "\n".join(rows)


RESCORE_FACTOR = 2.0


def _ratio_rule(new: float, base: float) -> dict:
    """new >= 2x base; undefined (passed None) when the baseline is 0 or negative."""
    if base <= 0:
        return {"new": new, "baseline": base, "threshold": None, "passed": None}
    return {"new": new, "baseline": base, "threshold": RESCORE_FACTOR * base, "passed": new >= RESCORE_FACTOR * base}


def _score(result: dict) -> dict:
    cl = result["cloze"]
    return {"answer_recall": result["recall"]["answer_recall"],
            "zeroed_answer_recall": result["recall"].get("zeroed_answer_recall"),
            "gap": cl["zeroed"]["answer_loss"] - cl["real"]["answer_loss"]}


def rescore_summary(old: dict, rescored: dict) -> dict:
    """old: {name: {answer_recall, gap}}; rescored: {name: eval result}. Relative pass rule: the
    'new' checkpoint needs answer recall and real-vs-zeroed loss gap each >= 2x the 'base' ones."""
    new_scores = {k: _score(v) for k, v in rescored.items()}
    rule = {"answer_recall": _ratio_rule(new_scores["new"]["answer_recall"], new_scores["base"]["answer_recall"]),
            "gap": _ratio_rule(new_scores["new"]["gap"], new_scores["base"]["gap"])}
    return {"checkpoints": {k: {"old": old[k], "rescored": new_scores[k], "cloze": rescored[k]["cloze"]}
                            for k in rescored},
            "rule": rule, "passed": all(r["passed"] is True for r in rule.values())}


def rescore_markdown(s: dict) -> str:
    def mark(r):
        return "undefined (baseline <= 0)" if r["passed"] is None else "PASS" if r["passed"] else "FAIL"
    rows = ["# Cloze re-score", "",
            f"- answer recall >= 2x baseline: {mark(s['rule']['answer_recall'])}",
            f"- real-minus-zeroed loss gap >= 2x baseline: {mark(s['rule']['gap'])}",
            f"- overall: {'PASS' if s['passed'] else 'FAIL'}", "",
            "| checkpoint | old answer recall | re-scored answer recall | zeroed answer recall | old gap | re-scored gap |",
            "|---|---|---|---|---|---|"]
    for name, c in s["checkpoints"].items():
        z = c["rescored"].get("zeroed_answer_recall")
        rows.append(f"| {name} | {c['old']['answer_recall']:.3f} | {c['rescored']['answer_recall']:.3f} | "
                    f"{'n/a' if z is None else f'{z:.3f}'} | "
                    f"{c['old']['gap']:.2f} | {c['rescored']['gap']:.2f} |")
    conds = ("real", "shuffled", "zeroed")
    rows += ["", "Cloze recall (aligned recall), re-scored:", "",
             "| checkpoint | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for name, c in s["checkpoints"].items():
        rows.append(f"| {name} | " + " | ".join(
            f"{c['cloze'][k]['cloze_recall']:.3f} ({c['cloze'][k]['aligned_recall']:.3f})" for k in conds) + " |")
    return "\n".join(rows)


FACT_GATE_RECALL = 0.13  # Stage A fact gate: cloze recall (real memory)
FACT_GATE_GAP = 1.5      # Stage A fact gate: zeroed - real cloze answer loss, nats
LENGTH_BANDS = ("terse_article_ratio", "full_article_ratio")  # Stage 2 bands (STAGE2_GATES) reported as warnings


def fact_gate(cloze: dict, density: dict, val: dict) -> dict:
    """Stage A gate. Facts pass = cloze recall real >= FACT_GATE_RECALL and cloze loss gap >= FACT_GATE_GAP.
    Length bands (the Stage 2 bands via stage3_gates) only produce warnings, never fail the gate."""
    recall = cloze["real"]["cloze_recall"]
    gap = cloze["zeroed"]["answer_loss"] - cloze["real"]["answer_loss"]
    checks = {"cloze_recall": {"value": recall, "threshold": FACT_GATE_RECALL, "passed": recall >= FACT_GATE_RECALL},
              "cloze_gap": {"value": gap, "threshold": FACT_GATE_GAP, "passed": gap >= FACT_GATE_GAP}}
    row = {**val, **{k: density.get(k) for k in LENGTH_BANDS}}
    warnings = [n for n in stage3_gates(row, None)["regressions"] if n in LENGTH_BANDS]
    return {"facts_passed": all(c["passed"] for c in checks.values()), "checks": checks,
            "length_warnings": warnings,
            "length_values": {n: row.get(n) for n in LENGTH_BANDS}}


def fact_gate_markdown(g: dict) -> str:
    rows = ["# Stage A fact gate", ""]
    for name, c in g["checks"].items():
        rows.append(f"- {name}: {c['value']:.3f} (threshold >= {c['threshold']}) {'PASS' if c['passed'] else 'FAIL'}")
    rows.append(f"- facts: {'PASS' if g['facts_passed'] else 'FAIL'}")
    for n in LENGTH_BANDS:
        v, (_, lo, hi) = g["length_values"][n], STAGE2_GATES[n]
        warn = "WARNING" if n in g["length_warnings"] else "ok"
        rows.append(f"- {n}: {'n/a' if v is None else f'{v:.3f}'} (band {lo} .. {hi}) {warn}")
    return "\n".join(rows)


# ---- Stage B final summary -----------------------------------------------------------------------

def fact_qa_final(qa: dict, cloze_recall: dict, density: dict, val: dict, control: dict | None) -> dict:
    """Stage B final: memory QA F1/EM real/shuffled/zeroed, ratio to the text-QA control vs K32_THRESHOLD
    (None when no control: undefined, not pass), regression-gate misses as warnings, cloze recall."""
    row = {**val, **{k: density.get(k) for k in (*LENGTH_BANDS, "terse_rouge_l")}, "qa_real_f1": qa["real"]["f1"]}
    g = stage3_gates(row, control)
    ratio = g["memory_over_control_f1"]
    return {"qa": {c: qa[c] for c in ("real", "shuffled", "zeroed")}, "qa_n": qa["n"],
            "control_f1": control.get("f1") if control else None, "ratio": ratio,
            "ratio_passed": None if ratio is None else ratio >= K32_THRESHOLD,
            "warnings": [n for n in g["regressions"] if n in STAGE2_GATES], "metrics": g["metrics"],
            "cloze_recall": cloze_recall["cloze_recall"]}


def fact_qa_final_markdown(s: dict) -> str:
    rows = ["# Stage B final summary", "", "| memory | EM | F1 |", "|---|---|---|"]
    rows += [f"| {c} | {s['qa'][c]['em']:.3f} | {s['qa'][c]['f1']:.3f} |" for c in ("real", "shuffled", "zeroed")]
    ctrl = "n/a" if s["control_f1"] is None else f"{s['control_f1']:.3f}"
    rows.append(f"\ntext-QA control F1: {ctrl} (QA n={s['qa_n']})")
    if s["ratio"] is None:
        rows.append(f"memory ÷ control F1: undefined (text-QA control missing), threshold {K32_THRESHOLD}")
    else:
        rows.append(f"memory ÷ control F1: {s['ratio']:.3f} (threshold {K32_THRESHOLD}) "
                    f"{'PASS' if s['ratio_passed'] else 'FAIL'}")
    rows.append(f"cloze recall: {s['cloze_recall']:.3f}")
    for n in s["warnings"]:
        v = s["metrics"].get(n)
        rows.append(f"- WARNING regression gate {n}: {'n/a' if v is None else f'{v:.3f}'}")
    return "\n".join(rows)


# ---- readout experiment ledger (scripts/experiment.py) ------------------------------------------

NOISE_F1 = 0.03  # at QA n=200, F1 gaps under this are noise: a floor "pass" needs at least this margin


def ledger_row(name: str, config_diff: dict, ev: dict | None, control: dict | None, floor: dict | None,
               wall_s: float, rationale: str = "", status: str | None = None) -> dict:
    """One ledger row. ev: {qa: evaluate_qa result, cloze: evaluate_cloze_recall result} or None (no eval,
    e.g. diverged); optional ev["val"] = the run's last validation row, whose length_ratio (<terse>/<full>)
    and answer_recall (<full>) score the summary and full-text tasks. floor: cached base-model no-memory QA {n, em, f1}. Status, unless given:
    done when real F1 >= floor F1 + NOISE_F1, else floor_failed."""
    row = {"name": name, "config_diff": config_diff, "qa_n": None, "qa": None, "over_control_f1": None,
           "floor_f1": None, "floor_passed": None, "cloze_recall": None, "length_ratio": None,
           "answer_recall": None, "no_memory_kl": None, "step_secs": None, "wall_s": wall_s,
           "status": status, "rationale": rationale}
    if ev is None:
        return row
    qa = ev["qa"]
    real = qa["real"]["f1"]
    passed = floor is not None and real >= floor["f1"] + NOISE_F1
    row.update({"qa_n": qa["n"], "qa": {c: qa[c] for c in ("real", "shuffled", "zeroed")},
                "over_control_f1": real / control["f1"] if control and control.get("f1") else None,
                "floor_f1": floor["f1"] if floor else None, "floor_passed": passed,
                "cloze_recall": ev["cloze"]["real"]["cloze_recall"],
                "length_ratio": ev.get("val", {}).get("length_ratio"),
                "answer_recall": ev.get("val", {}).get("answer_recall"),
                "no_memory_kl": ev.get("val", {}).get("no_memory_kl"),
                "step_secs": ev.get("val", {}).get("step_secs"),
                "status": status or ("done" if passed else "floor_failed")})
    return row


def ledger_markdown(rows: list[dict]) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    out = ["# Readout ledger", "",
           f"QA EM/F1 real / shuffled / zeroed. Floor: base model without memory; pass = real F1 >= floor F1 + {NOISE_F1}.",
           "",
           "| name | config diff | QA n | real EM/F1 | shuffled EM/F1 | zeroed EM/F1 | ÷ control F1 | floor F1 | floor pass "
           "| cloze recall | length ratio | answer recall | no-memory KL | step time | wall time | status | rationale |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        diff = ", ".join(f"{k}={v}" for k, v in r["config_diff"].items()) or "-"
        qa = r["qa"]
        cells = [f"{qa[c]['em']:.3f}/{qa[c]['f1']:.3f}" if qa else "-" for c in ("real", "shuffled", "zeroed")]
        fp = "-" if r["floor_passed"] is None else "PASS" if r["floor_passed"] else "FAIL"
        out.append(" | ".join([f"| {r['name']}", diff, "-" if r["qa_n"] is None else str(r["qa_n"]), *cells,
                               f(r["over_control_f1"]), f(r["floor_f1"]), fp, f(r["cloze_recall"]),
                               f(r.get("length_ratio")), f(r.get("answer_recall")), f(r.get("no_memory_kl")),
                               "-" if r.get("step_secs") is None else f"{r['step_secs']:.1f} s",
                               f"{r['wall_s'] / 3600:.2f} h", r["status"], r["rationale"] or "-"]) + " |")
    return "\n".join(out)


def append_ledger(ledger_dir, row: dict) -> None:
    """Appends row to ledger.jsonl and rewrites ledger.md from all rows."""
    d = Path(ledger_dir)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    (d / "ledger.md").write_text(ledger_markdown(read_ledger(d)) + "\n")


def read_ledger(ledger_dir) -> list[dict]:
    f = Path(ledger_dir) / "ledger.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l] if f.exists() else []
