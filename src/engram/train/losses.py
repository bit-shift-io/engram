import torch

ZERO_MEMORY_EPS = 1e-6


def reconstruction_loss(eng, batch: torch.Tensor) -> torch.Tensor:
    return eng.loss(batch, density="full")


@torch.no_grad()
def validation_loss(eng, chunks: torch.Tensor, batch_size: int) -> float:
    eng.eval()
    total = 0.0
    for i in range(0, len(chunks), batch_size):
        b = chunks[i : i + batch_size]
        total += float(reconstruction_loss(eng, b)) * len(b)
    eng.train()
    return total / len(chunks)


def no_memory_kl(eng, examples: list[dict]) -> torch.Tensor:
    """No-memory replay: KL(base || decoder) on the supervised (answer) positions of `examples`
    under zeroed memory. Base = the same decoder with all LoRA adapters disabled."""
    memory, ctrl, target, mmask, tmask, lmask = eng.terse_inputs(examples, zero_memory=True)
    # exactly-zero memory vectors give NaN grads through SmolLM2's decoder (finite forward); a 1e-6
    # fill is the eval's zeroed condition to within float noise and keeps grads finite
    memory = memory + ZERO_MEMORY_EPS
    dec = eng.decoder
    args = (memory, ctrl, target, mmask, tmask, lmask)
    student = dec._forward(*args, use_labels=False).logits
    # base reads the clean target (no training input dropout)
    use_lora, training = dec.use_lora, dec.training
    dec.use_lora, dec.training = False, False
    try:
        with torch.no_grad():
            base = dec._forward(*args, use_labels=False).logits
    finally:
        dec.use_lora, dec.training = use_lora, training
    n_pre, t = memory.shape[1] + ctrl.shape[1], target.shape[1]
    s = student[:, n_pre - 1 : n_pre - 1 + t].float().log_softmax(-1)
    b = base[:, n_pre - 1 : n_pre - 1 + t].float().log_softmax(-1)
    kl = (b.exp() * (b - s)).sum(-1)  # [B, T]
    sup = (dec._labels(target, tmask, lmask) != -100).float()
    return (kl * sup).sum() / sup.sum().clamp(min=1)
