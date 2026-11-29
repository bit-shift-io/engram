import pytest

from engram.config import Config, load_config


def write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_loads_yaml_into_dataclass(tmp_path):
    cfg = load_config(write(tmp_path, "model_name: m\ndevice: cuda\nk: 8\n"))
    assert isinstance(cfg, Config)
    assert (cfg.model_name, cfg.device, cfg.k, cfg.chunk_size) == ("m", "cuda", 8, 128)


def test_override_field(tmp_path):
    cfg = load_config(write(tmp_path, "k: 8\n"), overrides={"k": 4})
    assert cfg.k == 4


def test_rejects_unknown_field(tmp_path):
    with pytest.raises(ValueError, match="bogus"):
        load_config(write(tmp_path, "bogus: 1\n"))


def test_default_config_file_loads():
    cfg = load_config("configs/default.yaml")
    assert cfg.device == "cpu"


def test_rejects_ratio_outside_unit_interval(tmp_path):
    with pytest.raises(ValueError, match="answer_ratio"):
        load_config(write(tmp_path, "answer_ratio: 1.5\n"))


def test_rejects_ratio_without_the_data_it_draws_from(tmp_path):
    with pytest.raises(ValueError, match="answer_ratio=0.5 needs qa_train_samples"):
        load_config(write(tmp_path, "answer_ratio: 0.5\nqa_train_samples: 0\n"))


def test_rejects_unknown_checkpoint_retention(tmp_path):
    with pytest.raises(ValueError, match="ckpt_retention"):
        load_config(write(tmp_path, "ckpt_retention: some\n"))


def test_every_repo_config_is_valid():
    from pathlib import Path
    for p in sorted(Path("configs").rglob("*.yaml")):
        load_config(p)


def test_answer_only_mix_needs_no_terse_data(tmp_path):
    cfg = load_config(write(tmp_path, "answer_ratio: 1.0\nqa_train_samples: 10\nfull_ratio: 0.0\nterse_train_samples: 0\n"
                                      "cloze_ratio: 0.0\nsquad_cloze_ratio: 0.0\nmulti_full_ratio: 0.0\n"))
    assert cfg.answer_ratio == 1.0


def test_terse_remainder_still_needs_terse_data(tmp_path):
    with pytest.raises(ValueError, match="terse_train_samples"):
        load_config(write(tmp_path, "answer_ratio: 0.5\nfull_ratio: 0.0\nterse_train_samples: 0\n"))
