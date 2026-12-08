"""Scalar exercises for grouped policy objectives."""

import math

_ZERO_STD_THRESHOLD = 1e-8


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} phải là số hữu hạn, không nhận bool.")
    return float(value)


def _sample_std(values: list[float]) -> float:
    """Std mẫu (chia N - 1); một phần tử hoặc biến động bằng 0 cho std = 0."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là 'group', 'batch' hoặc 'none'.")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương, không nhận bool.")
    _finite_number(eps, "eps")
    if eps < 0:
        raise ValueError("eps phải không âm.")
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list số hữu hạn.")
    values = [_finite_number(value, "reward") for value in rewards]
    if not values:
        return ([], 0.0)
    if len(values) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    batch_std = _sample_std(values) if scale == "batch" else None
    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(values) // G
    for group_index in range(num_groups):
        group = values[group_index * G:(group_index + 1) * G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        std_for_count = batch_std if scale == "batch" else group_std
        if std_for_count <= _ZERO_STD_THRESHOLD:
            zero_std_groups += 1
        if scale == "group":
            denominator = group_std + eps
        elif scale == "batch":
            denominator = batch_std + eps
        else:
            denominator = 1.0
        if denominator == 0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend([(value - mean) / denominator for value in group])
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
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    ratio_value = _finite_number(ratio, "ratio")
    adv_value = _finite_number(adv, "adv")
    if ratio_value < 0:
        raise ValueError("ratio phải không âm.")
    eps_low_value = _finite_number(eps_low, "eps_low")
    eps_high_value = eps_low_value if eps_high is None else _finite_number(eps_high, "eps_high")
    if eps_low_value < 0 or eps_high_value < 0:
        raise ValueError("eps_low và eps_high phải không âm.")
    lower = 1.0 - eps_low_value
    upper = 1.0 + eps_high_value
    clipped = min(max(ratio_value, lower), upper)
    return -min(ratio_value * adv_value, clipped * adv_value)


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
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list lồng nhau.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số completion.")
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list):
            raise ValueError("Mỗi completion là list.")
        if len(losses) != len(flags):
            raise ValueError("Token loss và mask phải cùng độ dài trong từng completion.")
        for value in losses:
            _finite_number(value, "token loss")
        for flag in flags:
            if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("mask chỉ gồm int 0 hoặc 1.")
    if not per_token:
        return 0.0
    kept_per_completion: list[list[float]] = []
    for losses, flags in zip(per_token, mask):
        kept_per_completion.append([value for value, flag in zip(losses, flags) if flag == 1])
    if loss_type == "grpo":
        per_completion = [
            sum(kept) / len(kept) if kept else 0.0
            for kept in kept_per_completion
        ]
        return sum(per_completion) / len(per_completion)
    total = sum(sum(kept) for kept in kept_per_completion)
    count = sum(len(kept) for kept in kept_per_completion)
    if count == 0:
        return 0.0
    return total / count
