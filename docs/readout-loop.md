# Readout loop playbook

The unattended `/loop` session follows this file, one tick at a time. Each tick reads the ledger, decides
whether to stop, and otherwise starts at most one experiment. All state lives on disk, so killing the
session and starting `/loop` again later resumes where it stopped.

Start it with: `caffeinate -i claude` then `/loop 10m follow docs/readout-loop.md`. The machine must not
sleep, so always run under `caffeinate -i`.

## What the loop may change
- Only new or edited files under `configs/readout/`, and the `--rationale` text that goes into the ledger.
- No code edits, and no edits to `configs/readout/base.yaml` or the eval suite. If a lever you need is
  not a config key, stop and write that up in the final report.
- Out of scope: `<full>`/`<terse>` control tokens or control vectors for length, splitting memory or
  adapters per task, larger models, K=32, GPU.

## Files
- Ledger: `runs/readout/ledger.jsonl` (machine) and `runs/readout/ledger.md` (table). One row per experiment.
- Loop state: `runs/readout/loop.json` = `{"started": "<ISO>", "deadline": "<ISO started + 18 h>"}`.
- Per-experiment: `runs/readout/<name>/` (`state.json`, `config.yaml`, `train/`) and log
  `runs/readout/<name>.log`.
- Control (text QA, n=200): `runs/text_qa_control.json`, F1 0.687.

## Thresholds and rules
- Floor: QA F1 >= 0.196 (base model, no memory). The runner records `floor_failed` unless real F1 beats the
  floor by at least 0.03.
- Target: QA F1 >= 0.5x control, i.e. F1 >= 0.34.
- Cloze recall >= 0.13 (facts must stay in memory).
- Real > shuffled F1 (the answer must come from this memory, not any memory).
- Noise rule: at QA n=200, F1 gaps under 0.03 are noise. Never call one config better than another on a
  smaller gap. "Improved" in this file means real F1 at least 0.03 above the best earlier run.
- Ablation rule: if the answer-only ablation (`ablation_answer_only.yaml`) reaches >= 0.35x control
  (F1 >= 0.24), interference between tasks is the cause; favour configs that reduce the length-task share
  and say so in the rationale. If the ablation is below that, interference is not the main cause; favour
  levers that change how memory is read (prompts, no-memory replay, learning rates, adapter rank).
  If the evidence points to separate memory or adapters per task, stop: that is a new plan.
- Results are comparable only on the fixed eval suite: QA n=200 (real/shuffled/zeroed), base-model
  floor, cloze recall n=40. Never run full experiments with `--smoke`.

## Lever menu (all config keys, all smoke-tested)
- `answer_ratio`, `full_ratio`, `multi_full_ratio`, `cloze_ratio`, `squad_cloze_ratio` (task mix;
  `ablation_answer_only.yaml` is answer 1.0).
- `task_prompts: true` with `prompt_full`, `prompt_terse`, `prompt_answer` (exactly one `{question}`);
  needs `control_vectors: false` (`task_prompts.yaml`).
- `no_memory_ratio` (0-1), `no_memory_kl_weight` (`no_memory_replay.yaml`).
- `lr`, `encoder_lr_scale`, `steps`, `decoder_memory_adapter_rank`.
- `combined.yaml`: answer-only + prompts + no-memory replay.
Copy the nearest existing config to a new file and change only the keys the rationale names.

## One tick
1. If `pgrep -fl '[s]cripts/experiment.py'` finds a process, an experiment is running: print its name and
   last log line, and end the tick. (The `[s]` keeps pgrep from matching the shell that runs it.)
2. If `runs/readout/loop.json` is missing, write it with `started` = now and `deadline` = now + 18 h.
3. Read `runs/readout/ledger.md`. If a directory `runs/readout/<name>/` has no ledger row (a kill during
   training leaves no `state.json`; a kill during eval leaves one without `status`), it was interrupted: restart it with the same command (same `--name`, same config). It resumes
   from its last checkpoint; a finished experiment is a no-op. Then end the tick.
4. Check the stop rules below. If one holds, write the final report and stop the loop.
5. Pick the next config (first run: `ablation_answer_only.yaml`, then `task_prompts.yaml`,
   `no_memory_replay.yaml`, `combined.yaml` as baselines; after that, choose from the lever menu using the
   ledger and the ablation rule). Write it to `configs/readout/<name>.yaml` if it is new.
6. Write a rationale of 1-3 sentences: which ledger rows it builds on, which lever it changes, and what
   result would count as improved (>= 0.03 F1 above the best).
7. Start it in the background with the deadline:
   `HF_HOME=$PWD/.hf HF_HUB_OFFLINE=1 nohup caffeinate -i .venv/bin/python scripts/experiment.py --config configs/readout/<name>.yaml --name <name> --base configs/readout/base.yaml --deadline <deadline> --rationale "<rationale>" > runs/readout/<name>.log 2>&1 &`
   Exit status `over_budget` (printed on stderr) means not enough time is left: treat it as the 18 h stop.
   Use a new `<name>` for every experiment; reusing a name makes the run a no-op.

## Stop rules
- 18 h: now >= `deadline` in `loop.json`, or the runner refused with `over_budget`.
- Target hit: a row with status `done`, real F1 >= 0.34, cloze recall >= 0.13, and real > shuffled.
- Three non-improving runs in a row on the same lever: drop that lever. When every lever on the menu is
  dropped, stop.
- A `diverged` row is not a run on its lever's count, but two divergences in a row on one config family
  stop that family.

## Final report
Write `runs/readout/final_report.md` and print it:
- Best config (name, file, its diff vs base) and its QA F1 / control ratio.
- Floor check (real F1 vs 0.196 + 0.03), cloze recall vs 0.13, real vs shuffled vs zeroed.
- The ablation result and what the ablation rule says about it.
- The reasoning trail: each experiment in order with its rationale and outcome, quoting the ledger.
- Why the loop stopped, and which wins are within the 0.03 noise band (none of those count).
