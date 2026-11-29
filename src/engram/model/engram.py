"""Engram: encoder + decoder over one shared frozen base model."""

import torch
from torch import nn

from engram.config import Config
from engram.model.base import add_lora
from engram.model.decoder import Decoder
from engram.model.encoder import Encoder
from engram.model.memory import ControlEmbedding
from engram.tokens import add_control_tokens


class Engram(nn.Module):
    def __init__(self, base_model, tokenizer, cfg: Config):
        super().__init__()
        self.cfg, self.tokenizer = cfg, tokenizer
        self.control_ids = add_control_tokens(tokenizer, base_model)
        emb = base_model.get_input_embeddings().weight
        self.hidden_size = emb.shape[1]
        embed_rms = float(emb.pow(2).mean().sqrt())
        self.eos_id = tokenizer.eos_token_id
        self.lm = add_lora(base_model, cfg.lora_r, cfg.lora_alpha, cfg.lora_targets,
                           decoder=cfg.decoder_lora)
        ctrl_init = torch.randn(len(self.control_ids), self.hidden_size) * embed_rms
        self.control = ControlEmbedding(self.control_ids, ctrl_init)
        self.encoder = Encoder(self.lm, cfg.chunk_size, cfg.k, self.hidden_size, embed_rms,
                               center=cfg.center_memory,
                               segment_residual=cfg.memory_segment_residual,
                               layer=cfg.memory_layer, mask_dims=cfg.memory_mask_dims,
                               pooled_residual=cfg.memory_pooled_residual)
        self.decoder = Decoder(self.lm, self.control, use_lora=cfg.decoder_lora,
                               input_dropout=cfg.decoder_input_dropout, dropout_id=self.eos_id,
                               memory_adapter_rank=cfg.decoder_memory_adapter_rank,
                               control_token_ids=(list(self.control_ids.values())
                                                  if cfg.control_vectors else None),
                               text_prefix=cfg.task_prompts)
        if cfg.task_prompts:  # instruction text in place of the control token
            ask, tail = cfg.prompt_answer.split("{question}")
            tok = lambda s: tokenizer(s, add_special_tokens=False).input_ids  # noqa: E731
            self.prompt_ids = {"full": tok(cfg.prompt_full), "terse": tok(cfg.prompt_terse),
                               "answer": tok(ask)}
            self.answer_suffix = torch.tensor(tok(tail), dtype=torch.long)
        self.to(cfg.device)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids.to(self.cfg.device))

    def _control(self, density: str, batch: int) -> torch.Tensor:
        """[B, P] decoder prefix ids after memory: the control token, or (task_prompts) the
        instruction text."""
        if self.cfg.task_prompts:
            ids = torch.tensor(self.prompt_ids[density], dtype=torch.long, device=self.cfg.device)
            return ids.reshape(1, -1).expand(batch, -1)
        tid = self.control_ids[f"<{density}>"]
        return torch.full((batch, 1), tid, dtype=torch.long, device=self.cfg.device)

    def question_ids(self, question: torch.Tensor) -> torch.Tensor:
        """The <answer> question as the decoder reads it: with task_prompts, followed by the
        template text after {question} (e.g. "\\nAnswer:")."""
        if not self.cfg.task_prompts:
            return question
        return torch.cat([question, self.answer_suffix.to(question.device)], dim=-1)

    def loss(self, chunk_ids: torch.Tensor, density: str = "full") -> torch.Tensor:
        """Reconstruction loss: encode chunks, decode them back followed by EOS."""
        chunk_ids = chunk_ids.to(self.cfg.device)
        b = chunk_ids.shape[0]
        memory = self.encode(chunk_ids)
        eos = torch.full((b, 1), self.eos_id, dtype=torch.long, device=self.cfg.device)
        target = torch.cat([chunk_ids, eos], dim=1)
        return self.decoder.loss(memory, self._control(density, b), target)

    def terse_loss(self, examples: list[dict], memory_transform=None) -> torch.Tensor:
        """Loss over multi-chunk examples {chunks [n_i, C], target [T_i], density} (<terse>
        summaries or <full> article reconstruction); memory and
        targets are right-padded and masked so variable chunk counts batch together."""
        args = self.terse_inputs(examples, memory_transform)
        return self.decoder.loss(*args)

    def terse_inputs(self, examples: list[dict], memory_transform=None, zero_memory: bool = False):
        """Decoder inputs (memory, control, target, mmask, tmask, lmask) for `terse_loss`.
        zero_memory: skip the encoder and feed all-zero memory (no-memory replay)."""
        dev, k = self.cfg.device, self.cfg.k
        counts = [len(e["chunks"]) for e in examples]
        flat = torch.cat([e["chunks"] for e in examples]).to(dev)
        if zero_memory:
            mem = torch.zeros(len(flat), k, self.hidden_size, device=dev)
        else:
            mem = self.encode(flat.reshape(1, -1))[0].reshape(len(flat), k, -1)
        b, m = len(examples), max(counts) * k
        memory = mem.new_zeros(b, m, mem.shape[-1])
        mmask = torch.zeros(b, m, dtype=torch.long, device=dev)
        # <answer> examples: decoder input [memory][<answer>][question][answer]; the question is
        # attended (and flagged) but excluded from the loss.
        # (cloze examples carry a "question" too, under the <full> prompt: no answer suffix)
        seqs = [torch.cat([self.question_ids(e["question"]) if e["density"] == "answer" else e["question"],
                           e["target"]]) if "question" in e else e["target"]
                for e in examples]
        t = max(len(s) for s in seqs)
        target = torch.full((b, t), self.eos_id, dtype=torch.long, device=dev)
        tmask = torch.zeros(b, t, dtype=torch.long, device=dev)
        lmask = torch.ones(b, t, dtype=torch.long, device=dev)
        start = 0
        for i, (e, s, n) in enumerate(zip(examples, seqs, counts)):
            memory[i, : n * k] = mem[start : start + n].reshape(n * k, -1)
            mmask[i, : n * k] = 1
            start += n
            target[i, : len(s)] = s.to(dev)
            tmask[i, : len(s)] = 1
            lmask[i, : len(s) - len(e["target"])] = 0
        if memory_transform is not None:  # memory-necessity eval: shuffled / zeroed memory
            memory = memory_transform(memory)
        density = examples[0]["density"]
        return memory, self._control(density, b), target, mmask, tmask, lmask

    def tokenize_chunks(self, text: str) -> torch.Tensor:
        """Token ids [1, N*chunk_size], right-padded with EOS to a whole number of chunks."""
        ids = self.tokenizer(text, add_special_tokens=False).input_ids
        c = self.cfg.chunk_size
        ids = ids + [self.eos_id] * (-len(ids) % c or (c if not ids else 0))
        return torch.tensor([ids])

    @torch.no_grad()
    def generate(self, text: str, density: str = "full", max_new_tokens: int | None = None,
                 memory_transform=None) -> str:
        memory = self.encode(self.tokenize_chunks(text))
        if memory_transform is not None:  # memory-necessity eval, e.g. zeroed memory
            memory = memory_transform(memory)
        n = max_new_tokens or memory.shape[1] // self.cfg.k * self.cfg.chunk_size + 1
        out = self.decoder.generate(memory, self._control(density, 1), n, self.eos_id)
        return self.tokenizer.decode(out, skip_special_tokens=True)
