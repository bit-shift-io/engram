---
name: zero-memory-nan-grads
description: exactly-zero memory gives NaN gradients through SmolLM2 (forward stays finite); train with ZERO_MEMORY_EPS or mask memory out; evals under no_grad are fine
metadata:
  type: convention
---

**Why:** The forward pass and loss look normal, so the NaN only shows up as an unexplained divergence a step or two later.
**How to apply:** Whenever a training loss feeds the decoder zeroed or ablated memory with gradients on (no-memory replay, memory-dropout ideas, new ablation losses).

- Exactly-zero memory vectors give finite logits but NaN gradients through the SmolLM2 decoder.
- For training, add `engram.train.losses.ZERO_MEMORY_EPS` (1e-6) to the memory, or mask the memory slots out. The 1e-6 fill matches the eval's zeroed condition to within float noise.
- Evals (real/shuffled/zeroed) can keep exact zeros: they run under `torch.no_grad()`.
- `Decoder._forward` refuses exact-zero memory when gradients are enabled (padded slots excluded), so this now fails immediately with a message instead of diverging. Don't remove that guard to get a run going.
