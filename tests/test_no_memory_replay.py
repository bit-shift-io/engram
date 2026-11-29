"""No-memory replay: a share of <answer> batches runs with zeroed memory, loss = KL to the frozen base."""

import pytest
import torch

from engram.train.losses import no_memory_kl


def _examples(n=2):
    torch.manual_seed(0)
    return [{"chunks": torch.randint(2, 64, (2, 8)), "question": torch.tensor([10, 11]),
             "target": torch.tensor([12, 0]), "density": "answer", "answers": ["w10"]}
            for _ in range(n)]


@pytest.mark.parametrize("prompts", [{}, {"task_prompts": True, "control_vectors": False,
                                           "prompt_answer": "w4 {question} w5"}])
def test_kl_is_zero_when_decoder_is_the_base_model(tiny_engram, prompts):
    eng = tiny_engram(chunk_size=8, k=4, **prompts)
    eng.decoder.use_lora = False
    assert abs(float(no_memory_kl(eng, _examples()))) < 1e-6


def test_replay_keys_are_validated():
    import pytest
    from engram.config import Config, validate

    with pytest.raises(ValueError, match="no_memory_ratio"):
        validate(Config(no_memory_ratio=1.5))
    with pytest.raises(ValueError, match="no_memory_kl_weight"):
        validate(Config(no_memory_kl_weight=-1.0))
    with pytest.raises(ValueError, match="no_memory_ratio"):
        validate(Config(no_memory_ratio=0.2))  # no <answer> batches to replay
    validate(Config(no_memory_ratio=0.2, answer_ratio=0.5, qa_train_samples=10, full_ratio=1.0))


def _train(tmp_path, **kw):
    import json
    from dataclasses import replace

    from engram.config import Config
    from engram.data.qa import make_qa_example
    from engram.model.engram import Engram
    from engram.train.trainer import train
    from conftest import make_tiny_model, make_tiny_tokenizer

    tok = make_tiny_tokenizer()
    qa = [make_qa_example(tok, " ".join(f"w{(i + j) % 60}" for j in range(4 + 7 * i)),
                          f"w{40 + i} w50", f"w{i + 2}", 8, 4, answers=[f"w{i + 2}"])
          for i in range(4)]
    g = torch.Generator().manual_seed(0)
    tr, va = torch.randint(2, 64, (16, 8), generator=g), torch.randint(2, 64, (4, 8), generator=g)
    cfg = replace(Config(chunk_size=8, k=4, steps=3, batch_size=2, grad_accum=2, warmup_steps=1,
                         val_interval=3, ckpt_interval=3, run_dir=str(tmp_path), lr=1e-2,
                         answer_ratio=1.0, qa_train_samples=4), **kw)
    torch.manual_seed(0)
    run = train(Engram(make_tiny_model(), tok, cfg), cfg, tr, va, answer_train=qa, answer_val=qa[:2])
    return [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]


def test_replay_logs_kl_and_step_time_up_to_the_val_row(tmp_path):
    rows = _train(tmp_path, no_memory_ratio=1.0)
    steps = [r for r in rows if "train_loss" in r]
    assert all(r["n_no_memory"] == 2 and r["no_memory_kl"] > -1e-6 for r in steps)
    val = [r for r in rows if "val_loss" in r][-1]
    assert val["no_memory_kl"] > -1e-6 and val["step_secs"] > 0


def test_ratio_zero_leaves_training_identical(tmp_path):
    off = _train(tmp_path / "off")
    zero = _train(tmp_path / "zero", no_memory_ratio=0.0, no_memory_kl_weight=5.0)
    key = lambda rs: [r.get("train_loss") for r in rs]  # noqa: E731
    assert key(off) == key(zero)
    assert not any("no_memory_kl" in r for r in zero)


def test_ledger_carries_kl_and_step_time():
    from engram.eval.report import ledger_markdown, ledger_row

    qa = {"n": 40, **{c: {"em": 0.0, "f1": 0.1} for c in ("real", "shuffled", "zeroed")}}
    cloze = {"real": {"cloze_recall": 0.1}}
    r = ledger_row("nm", {}, {"qa": qa, "cloze": cloze, "val": {"no_memory_kl": 0.25, "step_secs": 12.5}},
                   None, {"f1": 0.2}, 1.0)
    assert r["no_memory_kl"] == 0.25 and r["step_secs"] == 12.5
    md = ledger_markdown([r])
    assert "no-memory KL" in md and "0.250" in md and "12.5 s" in md


def test_exactly_zero_memory_with_grads_fails_fast(tiny_engram):
    """Exactly-zero memory gives NaN grads through SmolLM2 (finite forward): refuse it up front."""
    eng = tiny_engram(chunk_size=8, k=4)
    memory, ctrl, target, mmask, tmask, lmask = eng.terse_inputs(_examples(), zero_memory=True)
    with pytest.raises(ValueError, match="ZERO_MEMORY_EPS"):
        eng.decoder.loss(memory, ctrl, target, mmask, tmask, lmask)


def test_zero_memory_allowed_without_grads_or_with_eps_fill(tiny_engram):
    from engram.train.losses import ZERO_MEMORY_EPS

    eng = tiny_engram(chunk_size=8, k=4)
    memory, ctrl, target, mmask, tmask, lmask = eng.terse_inputs(_examples(), zero_memory=True)
    with torch.no_grad():  # evals: zeroed memory condition
        assert torch.isfinite(eng.decoder.loss(memory, ctrl, target, mmask, tmask, lmask))
    assert torch.isfinite(eng.decoder.loss(memory + ZERO_MEMORY_EPS, ctrl, target, mmask, tmask, lmask))
