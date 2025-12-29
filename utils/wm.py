import torch
import torch.nn.functional as F


def int_to_bits(x: torch.Tensor, num_bits: int):
    """
    将整数张量转换为二进制比特表示 (低位在右)。
    Args:
        x: (B,) int tensor
        num_bits: 位宽
    Returns:
        bits: (B, num_bits) float tensor in {0,1}
    """
    device = x.device
    B = x.numel()
    x = x.view(-1, 1).long()
    powers = (2 ** torch.arange(num_bits, device=device)).view(1, -1)
    # 使用新的 API 避免弃用警告
    bits = (torch.div(x, powers, rounding_mode='trunc')) % 2
    return bits.float()


def bits_to_int(bits: torch.Tensor):
    """
    由二进制比特还原整数，bits 最后一维为位宽，最低位在 bits[...,0]
    """
    device = bits.device
    powers = (2 ** torch.arange(bits.size(-1), device=device)).view(*([1] * (bits.dim() - 1)), -1)
    return (bits * powers).sum(dim=-1).long()


def sample_payload_batch(
    batch_size: int,
    max_payload_bits: int = 64,
    len_token_bits: int = 8,
    min_payload_bits: int = 8,
    device: torch.device = torch.device("cpu"),
):
    """
    随机生成 payload（可变长）和 mask。
    Returns:
        bits: (B, len_token_bits + max_payload_bits) float {0,1}
        mask: 同形状，1 表示有效位
        payload_len: (B,) int
    """
    payload_len = torch.randint(low=min_payload_bits, high=max_payload_bits + 1, size=(batch_size,), device=device)
    payload_bits = torch.randint(0, 2, (batch_size, max_payload_bits), device=device).float()
    payload_mask = torch.arange(max_payload_bits, device=device).unsqueeze(0) < payload_len.unsqueeze(1)

    len_bits = int_to_bits(payload_len, len_token_bits)
    len_mask = torch.ones_like(len_bits)

    bits = torch.cat([len_bits, payload_bits], dim=1)
    mask = torch.cat([len_mask, payload_mask.float()], dim=1)
    return bits, mask.float(), payload_len


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor):
    """
    带 mask 的 BCE loss，mask 为 {0,1}。
    """
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp(min=1e-6)
    return loss.sum() / denom


def masked_bit_accuracy(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor):
    """
    计算带 mask 的 bit-level accuracy。
    """
    preds = (torch.sigmoid(logits) > 0.5).float()
    correct = ((preds == targets) * mask).sum()
    denom = mask.sum().clamp(min=1e-6)
    return (correct / denom).item()


def decode_length_from_logits(logits: torch.Tensor, len_token_bits: int, max_payload_bits: int):
    """
    由 logits 预测长度，输出 (B,) int，限制在 [0, max_payload_bits]
    """
    len_logits = logits[:, :len_token_bits]
    len_bits = (torch.sigmoid(len_logits) > 0.5).float()
    lengths = bits_to_int(len_bits).clamp(min=0, max=max_payload_bits)
    return lengths
