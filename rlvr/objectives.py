"""Scalar exercises for grouped policy objectives."""

import math


def _check_finite(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    return float(val)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")
    clean_rewards = [_check_finite(r, "reward") for r in rewards]
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive int")
    if len(clean_rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    eps_val = _check_finite(eps, "eps")
    if eps_val < 0.0:
        raise ValueError("eps must be non-negative")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")

    if not clean_rewards:
        return [], 0.0

    batch_std = _sample_std(clean_rewards) if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(clean_rewards) // G

    for start in range(0, len(clean_rewards), G):
        grp = clean_rewards[start:start + G]
        mean_g = sum(grp) / G
        std_g = _sample_std(grp)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1
        denom = 1.0 if scale == "none" else (ref_std + eps_val)
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((r - mean_g) / denom for r in grp)

    return advantages, zero_std_groups / num_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    r = _check_finite(ratio, "ratio")
    if r < 0.0:
        raise ValueError("ratio must be non-negative")
    a = _check_finite(adv, "adv")
    low = _check_finite(eps_low, "eps_low")
    if low < 0.0:
        raise ValueError("eps_low must be non-negative")
    high = low if eps_high is None else _check_finite(eps_high, "eps_high")
    if high < 0.0:
        raise ValueError("eps_high must be non-negative")

    clipped = min(max(r, 1.0 - low), 1.0 + high)
    return float(-min(r * a, clipped * a))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    kept_rows: list[list[float]] = []
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Each row in per_token and mask must be lists of equal length")
        kept: list[float] = []
        for val, m in zip(row_loss, row_mask):
            v = _check_finite(val, "token_loss")
            if isinstance(m, bool) or not isinstance(m, int) or m not in (0, 1):
                raise ValueError("mask values must be int 0 or 1")
            if m == 1:
                kept.append(v)
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        comp_means = [(sum(row) / len(row)) if row else 0.0 for row in kept_rows]
        return sum(comp_means) / len(comp_means)

    total_loss = sum(sum(row) for row in kept_rows)
    total_tokens = sum(len(row) for row in kept_rows)
    return 0.0 if total_tokens == 0 else total_loss / total_tokens
