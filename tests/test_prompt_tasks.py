"""task_prompts: instruction text replaces the <full>/<terse>/<answer> control tokens in training and eval."""

import pytest
import torch

from engram.config import Config, validate

PROMPTS = {"task_prompts": True, "prompt_full": "w1 w2", "prompt_terse": "w3",
           "prompt_answer": "w4 {question} w5"}


def test_task_prompts_with_control_vectors_is_rejected():
    with pytest.raises(ValueError, match="task_prompts"):
        validate(Config(task_prompts=True, control_vectors=True))


def test_answer_template_needs_one_question_slot():
    with pytest.raises(ValueError, match="prompt_answer"):
        validate(Config(task_prompts=True, prompt_answer="Answer:"))


def _ids(eng, text):
    return eng.tokenizer(text, add_special_tokens=False).input_ids


def _contains(row: list[int], sub: list[int]) -> bool:
    return any(row[i : i + len(sub)] == sub for i in range(len(row) - len(sub) + 1))


class _Spy:
    """Records token ids fed to the base embedding and calls to the control-token embedding."""

    def __init__(self, eng):
        self.rows, self.control_calls = [], 0
        self.hooks = [
            eng.lm.get_input_embeddings().register_forward_hook(
                lambda m, a, o: self.rows.extend(a[0].tolist())),
            eng.control.register_forward_hook(lambda m, a, o: self._ctrl()),
        ]

    def _ctrl(self):
        self.control_calls += 1

    def close(self):
        for h in self.hooks:
            h.remove()


def _examples(n=2):
    torch.manual_seed(0)
    return [{"chunks": torch.randint(2, 64, (2, 8)), "question": torch.tensor([10, 11]),
             "target": torch.tensor([12, 0]), "density": "answer", "answers": ["w10"]}
            for _ in range(n)]


def test_prompt_training_batches_carry_instructions_not_control_tokens(tiny_engram):
    eng = tiny_engram(chunk_size=8, k=4, **PROMPTS)
    ctrl_ids = set(eng.control_ids.values())
    spy = _Spy(eng)
    eng.loss(torch.randint(2, 64, (2, 8)), "full")
    full_rows = list(spy.rows)
    spy.rows.clear()
    terse = [{"chunks": torch.randint(2, 64, (1, 8)), "target": torch.tensor([5, 0]), "density": "terse"}]
    eng.terse_loss(terse)
    terse_rows = list(spy.rows)
    spy.rows.clear()
    eng.terse_loss(_examples())
    answer_rows = list(spy.rows)
    spy.close()
    assert spy.control_calls == 0
    assert any(_contains(r, _ids(eng, "w1 w2")) for r in full_rows)
    assert any(_contains(r, _ids(eng, "w3")) for r in terse_rows)
    # answer: [memory][prefix] then [question][suffix][answer]
    assert any(r == _ids(eng, "w4") for r in answer_rows)
    assert any(_contains(r, [10, 11] + _ids(eng, "w5") + [12]) for r in answer_rows)
    assert not ctrl_ids & {t for r in full_rows + terse_rows + answer_rows for t in r}


def test_prompt_evals_use_instructions_not_control_tokens(tiny_engram):
    from engram.eval.density import evaluate_density
    from engram.eval.qa import evaluate_qa
    from engram.eval.recall import evaluate_recall

    eng = tiny_engram(chunk_size=8, k=4, **PROMPTS)
    spy = _Spy(eng)
    evaluate_qa(eng, _examples(), max_new_tokens=2, zero_shot=False)
    qa_rows = list(spy.rows)
    evaluate_density(eng, [{"chunks": torch.randint(2, 64, (1, 8)), "target": torch.tensor([5, 0])}],
                     max_full_tokens=2, max_terse_tokens=2)
    evaluate_recall(eng, [{"chunks": torch.randint(2, 64, (1, 8)), "answers": ["w8"]}])
    spy.close()
    assert spy.control_calls == 0
    assert any(r == [10, 11] + _ids(eng, "w5") for r in qa_rows)
    assert not set(eng.control_ids.values()) & {t for r in spy.rows for t in r}


def test_flag_off_keeps_the_control_token_prefix(tiny_engram):
    eng = tiny_engram(chunk_size=8, k=4)
    assert eng._control("terse", 2).tolist() == [[eng.control_ids["<terse>"]]] * 2
    assert torch.equal(eng.question_ids(torch.tensor([10, 11])), torch.tensor([10, 11]))


def test_old_control_token_checkpoint_loads_into_a_prompt_model(tiny_engram, tmp_path):
    from engram.train.trainer import load_checkpoint, save_checkpoint

    old = tiny_engram(chunk_size=8, k=4)
    opt = torch.optim.AdamW(old.trainable_parameters())
    save_checkpoint(old, opt, 3, tmp_path / "ck.pt")
    new = tiny_engram(chunk_size=8, k=4, **PROMPTS)
    assert load_checkpoint(new, tmp_path / "ck.pt") == 3
    new.terse_loss(_examples())


def test_ledger_scores_summary_and_full_text_tasks():
    from engram.eval.report import ledger_markdown, ledger_row

    qa = {"n": 40, **{c: {"em": 0.1, "f1": 0.2} for c in ("real", "shuffled", "zeroed")}}
    cloze = {"real": {"cloze_recall": 0.1}}
    # last validation row of the trained run (trainer: density length_ratio, <full> answer_recall)
    val = {"step": 500, "length_ratio": 0.25, "answer_recall": 0.4}
    row = ledger_row("p", {}, {"qa": qa, "cloze": cloze, "val": val}, None, {"f1": 0.1}, 1.0)
    assert row["length_ratio"] == 0.25 and row["answer_recall"] == 0.4
    md = ledger_markdown([row])
    assert "length ratio | answer recall" in md and "| 0.250 | 0.400 |" in md
    assert ledger_row("q", {}, {"qa": qa, "cloze": cloze}, None, None, 1.0)["length_ratio"] is None


def test_cloze_full_examples_get_the_full_prompt_without_the_answer_suffix(tiny_engram):
    eng = tiny_engram(chunk_size=8, k=4, **PROMPTS)
    spy = _Spy(eng)
    eng.terse_loss([{"chunks": torch.randint(2, 64, (1, 8)), "question": torch.tensor([10, 11]),
                     "target": torch.tensor([12, 0]), "density": "full"}])
    spy.close()
    assert _ids(eng, "w1 w2") in spy.rows
    assert [10, 11, 12, 0] in spy.rows
