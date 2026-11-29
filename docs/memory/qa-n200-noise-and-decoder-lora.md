---
name: qa-n200-noise-and-decoder-lora
description: QA F1 gaps under ~0.03 at n=200 are noise; Stage B already trained decoder LoRA at 3e-4, so "unfreeze the decoder" is not a new lever
metadata:
  type: context
---

**Why:** Found while planning memory-readout experiments (2026-11-29).
**How to apply:** When comparing readout experiments or proposing a decoder-side fix.

- At QA n=200, treat F1 differences under 0.03 as noise. Do not call a config better on less.
- `configs/stage_b_answer.yaml` has `decoder_lora: true`, `lr: 0.0003`. The 0.256× result already includes a trained decoder LoRA. See [[fact-qa-stages-result]].
- SmolLM2-135M follows instructions poorly; prompt-based tasks must be trained, not assumed.
