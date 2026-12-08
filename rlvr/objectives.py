"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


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
    if not isinstance(rewards, list) or any(not _is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số hữu hạn.")
    if type(G) is not int or G <= 0:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none.")
    if not _is_finite_number(eps) or eps < 0.0:
        raise ValueError("eps phải là số hữu hạn không âm.")
    if not rewards:
        return ([], 0.0)

    vals = [float(r) for r in rewards]
    batch_std = _sample_std(vals) if scale == "batch" else 0.0
    num_groups = len(vals) // G
    advantages = []
    zero_std_groups = 0

    for g in range(num_groups):
        group = vals[g * G:(g + 1) * G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        check_std = batch_std if scale == "batch" else std_g
        if check_std <= 1e-8:
            zero_std_groups += 1
        if scale == "group":
            denom = std_g + eps
        elif scale == "batch":
            denom = batch_std + eps
        else:
            denom = 1.0
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((r - mean_g) / denom for r in group)

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or ratio < 0.0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_number(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        eps_high_val = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or eps_high < 0.0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        eps_high_val = float(eps_high)

    ratio_f = float(ratio)
    adv_f = float(adv)
    clipped = min(max(ratio_f, 1.0 - float(eps_low)), 1.0 + eps_high_val)
    loss = -min(ratio_f * adv_f, clipped * adv_f)
    return 0.0 if loss == 0.0 else float(loss)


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
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")

    kept_rows = []
    for row_loss, row_mask in zip(per_token, mask, strict=True):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept = []
        for val, m in zip(row_loss, row_mask, strict=True):
            if not _is_finite_number(val):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("mask chỉ được chứa int 0 hoặc 1.")
            if m == 1:
                kept.append(float(val))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        comp_means = [sum(kept) / len(kept) if kept else 0.0 for kept in kept_rows]
        return sum(comp_means) / len(comp_means)

    total_tokens = sum(len(kept) for kept in kept_rows)
    if total_tokens == 0:
        return 0.0
    total_loss = sum(sum(kept) for kept in kept_rows)
    return total_loss / total_tokens
