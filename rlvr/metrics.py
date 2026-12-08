"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for name, value in (("n", n), ("c", c), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là int, không nhận bool.")
    if not 1 <= k <= n:
        raise ValueError("Cần 1 <= k <= n.")
    if not 0 <= c <= n:
        raise ValueError("Cần 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} phải là số hữu hạn, không nhận bool.")
    return float(value)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for data, name in ((a, "a"), (b, "b"), (families, "families")):
        if not isinstance(data, dict) or not data:
            raise ValueError(f"{name} phải là dict khác rỗng.")
        for key, value in data.items():
            if not isinstance(key, str) or not key:
                raise ValueError("ID phải là str khác rỗng.")
            if name == "families":
                if not isinstance(value, str) or not value:
                    raise ValueError("Tên họ phải là str khác rỗng.")
            else:
                _finite(value, name)
    if set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID.")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters phải là int dương, không nhận bool.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int, không nhận bool.")

    by_family: dict[str, list[float]] = {}
    for id_, family in sorted(families.items()):
        by_family.setdefault(family, []).append(a[id_] - b[id_])
    family_names = sorted(by_family)

    deltas = [a[id_] - b[id_] for id_ in sorted(a)]
    mean = sum(deltas) / len(deltas)

    rng = random.Random(seed)
    round_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        count = 0
        for family in family_names:
            group = by_family[family]
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
                count += 1
        round_means.append(total / count)
    round_means.sort()
    lo = round_means[math.ceil(0.025 * iters) - 1]
    hi = round_means[math.ceil(0.975 * iters) - 1]
    return (mean, lo, hi)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not rows:
        return {}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list dict.")
    k_values = list(k_list)
    if not k_values or len(set(k_values)) != len(k_values):
        raise ValueError("k_list là dãy int dương duy nhất.")
    for k in k_values:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k trong k_list phải là int dương, không nhận bool.")

    groups: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng là dict.")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        if isinstance(row.get("sample_idx"), bool) or not isinstance(row.get("sample_idx"), int) \
                or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm, không nhận bool.")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"Trường {key} phải là bool.")
        if isinstance(row.get("correct"), bool) or not isinstance(row.get("correct"), int) \
                or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1, không nhận bool.")
        if isinstance(row.get("length"), bool) or not isinstance(row.get("length"), int) \
                or row["length"] < 0:
            raise ValueError("length phải là int không âm, không nhận bool.")
        pair = (row["checkpoint"], row["id"])
        entry = groups.setdefault(pair, {"family": row["family"], "rows": []})
        if entry["family"] != row["family"]:
            raise ValueError("Một cặp checkpoint và id chỉ được thuộc một họ.")
        entry["rows"].append(row)
    for pair, entry in groups.items():
        pairs = [(row["sample_idx"], row["greedy"]) for row in entry["rows"]]
        if len(set(pairs)) != len(pairs):
            raise ValueError("sample_idx không được lặp trong cặp checkpoint và id.")
        if not any(not row["greedy"] for row in entry["rows"]):
            raise ValueError("Mỗi cặp cần ít nhất một mẫu thường (greedy=False).")
        if sum(row["greedy"] for row in entry["rows"]) != 1:
            raise ValueError("Mỗi cặp cần đúng một dòng greedy.")
    min_sampled = min(sum(not row["greedy"] for row in entry["rows"])
                      for entry in groups.values())
    for k in k_values:
        if k > min_sampled:
            raise ValueError(f"k={k} vượt số mẫu thường của một cặp checkpoint và id.")

    def scores(rows_subset: list[dict]) -> dict:
        by_id: dict[str, list[dict]] = {}
        for row in rows_subset:
            by_id.setdefault(row["id"], []).append(row)
        result: dict = {}
        for k in k_values:
            estimates = []
            for id_rows in by_id.values():
                sampled = [row for row in id_rows if not row["greedy"]]
                estimates.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
            result[f"pass_at_{k}"] = sum(estimates) / len(estimates)
        greedy_rows = [row for row in rows_subset if row["greedy"]]
        result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        result["format_rate"] = sum(r["formatted"] for r in rows_subset) / len(rows_subset)
        result["truncation_rate"] = sum(r["truncated"] for r in rows_subset) / len(rows_subset)
        result["mean_length"] = sum(r["length"] for r in rows_subset) / len(rows_subset)
        return result

    checkpoints = sorted({pair[0] for pair in groups})
    summaries: dict = {}
    for checkpoint in checkpoints:
        cp_rows = [row for pair, entry in groups.items() if pair[0] == checkpoint
                   for row in entry["rows"]]
        families = sorted({row["family"] for row in cp_rows})
        by_family = {family: scores([row for row in cp_rows if row["family"] == family])
                     for family in families}
        summaries[checkpoint] = scores(cp_rows) | {"by_family": by_family}
    return summaries
