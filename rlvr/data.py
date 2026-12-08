"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi.")

    pos = 0

    def skip_spaces():
        nonlocal pos
        while pos < len(expr) and expr[pos].isspace():
            pos += 1

    def parse_literal():
        nonlocal pos
        skip_spaces()
        if pos >= len(expr):
            raise ValueError("Thiếu literal số nguyên.")

        negative = False
        if expr[pos] == "-":
            negative = True
            pos += 1
            if pos >= len(expr) or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Dấu trừ chỉ được đứng trước literal.")

        if not ("0" <= expr[pos] <= "9"):
            raise ValueError("Chỉ cho phép literal số nguyên thập phân.")
        start = pos
        while pos < len(expr) and "0" <= expr[pos] <= "9":
            pos += 1
        value = int(expr[start:pos])
        return -value if negative else value

    def parse_factor():
        nonlocal pos
        skip_spaces()
        if pos < len(expr) and expr[pos] == "(":
            pos += 1
            node = parse_additive()
            skip_spaces()
            if pos >= len(expr) or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return node
        if pos < len(expr) and expr[pos] == "-":
            return parse_literal()
        if pos < len(expr) and "0" <= expr[pos] <= "9":
            return parse_literal()
        raise ValueError("Cú pháp biểu thức không hợp lệ.")

    def parse_multiplicative():
        nonlocal pos
        node = parse_factor()
        while True:
            skip_spaces()
            if pos >= len(expr) or expr[pos] != "*":
                break
            pos += 1
            right = parse_factor()
            node = ("*", node, right)
        return node

    def parse_additive():
        nonlocal pos
        node = parse_multiplicative()
        while True:
            skip_spaces()
            if pos >= len(expr) or expr[pos] not in "+-":
                break
            op = expr[pos]
            pos += 1
            right = parse_multiplicative()
            node = (op, node, right)
        return node

    def canonical(node):
        if isinstance(node, int):
            return str(node)
        op, left, right = node
        left_text = canonical(left)
        right_text = canonical(right)
        if op in "+*":
            left_text, right_text = sorted((left_text, right_text))
        return "(" + left_text + op + right_text + ")"

    root = parse_additive()
    skip_spaces()
    if pos != len(expr):
        raise ValueError("Chuỗi biểu thức dư hoặc có ký tự không hợp lệ.")
    return canonical(root)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    if not isinstance(heldout_families, tuple):
        raise ValueError("heldout_families phải là tuple.")
    for family in heldout_families:
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Họ held-out không hợp lệ.")
    heldout_set = set(heldout_families)

    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family", "expr", "prompt", "split"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")

        row_id = row["id"]
        family = row["family"]
        expr = row["expr"]
        prompt = row["prompt"]
        split = row["split"]
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id không hợp lệ.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family không hợp lệ.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là chuỗi.")
        if not isinstance(prompt, list):
            raise ValueError("prompt phải là danh sách message.")
        for message in prompt:
            if not isinstance(message, dict):
                raise ValueError("Mỗi message phải là dict.")
            if not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
                raise ValueError("Message phải có role và content dạng chuỗi.")
        if not isinstance(split, str) or split not in ("train_pool", "dev", "heldout"):
            raise ValueError("split không hợp lệ.")
        if family not in heldout_set and split not in ("train_pool", "dev"):
            raise ValueError("Họ ngoài held-out chỉ được có split train_pool hoặc dev.")

        try:
            fingerprint = expr_fingerprint(expr)
            prompt_digest = prompt_hash(prompt)
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("Dữ liệu dòng không thể chuẩn hóa.") from error

        effective_split = "heldout" if family in heldout_set else split
        priority = {"heldout": 0, "dev": 1, "train_pool": 2}[effective_split]
        candidates.append((row_id, priority, canonical, fingerprint, prompt_digest, row))

    by_id = {}
    for candidate in candidates:
        row_id = candidate[0]
        by_id.setdefault(row_id, []).append(candidate)

    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()
    result = {"train_pool": [], "dev": [], "heldout": []}
    for row_id in sorted(by_id):
        chosen = min(by_id[row_id], key=lambda item: (item[1], item[2]))
        _, _, _, fingerprint, prompt_digest, row = chosen
        if row_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(prompt_digest)
        seen_fingerprints.add(fingerprint)
        effective_split = "heldout" if row["family"] in heldout_set else row["split"]
        result[effective_split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not math.isfinite(p) or p < 0 or p > 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not isinstance(lo, int) or isinstance(lo, bool) or not isinstance(hi, int) or isinstance(hi, bool):
        raise ValueError("lo và hi phải là int.")
    if lo < 0 or hi > 8 or lo > hi:
        raise ValueError("lo và hi phải thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách.")

    seen_ids = set()
    eligible = []
    families = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi passrate phải là dict.")
        for key in ("id", "family", "c"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")
        row_id = row["id"]
        family = row["family"]
        c = row["c"]
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id không hợp lệ.")
        if row_id in seen_ids:
            raise ValueError("ID passrate bị lặp.")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family không hợp lệ.")
        if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row:
            row_n = row["n"]
            if not isinstance(row_n, int) or isinstance(row_n, bool) or row_n != 8:
                raise ValueError('Trường "n" của passrate phải bằng 8.')
        if lo <= c <= hi:
            eligible.append((row_id, family, c))

    if len(eligible) < n:
        raise ValueError("Không đủ dòng đủ điều kiện.")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if not per_family:
        return [item[0] for item in eligible[:n]]

    for row_id, family, c in eligible:
        families.setdefault(family, []).append(row_id)
    selected = []
    family_names = sorted(families)
    while len(selected) < n:
        added = False
        for family in family_names:
            if families[family]:
                selected.append(families[family].pop(0))
                added = True
                if len(selected) == n:
                    break
        if not added:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là danh sách.")

    seen_ids = set()
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi passrate phải là dict.")
        for key in ("id", "family", "c"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")
        row_id = row["id"]
        family = row["family"]
        c = row["c"]
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id không hợp lệ.")
        if row_id in seen_ids:
            raise ValueError("ID passrate bị lặp.")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family không hợp lệ.")
        if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row:
            row_n = row["n"]
            if not isinstance(row_n, int) or isinstance(row_n, bool) or row_n != 8:
                raise ValueError('Trường "n" của passrate phải bằng 8.')
        by_id[row_id] = c

    requested = set()
    probabilities = []
    for row_id in ids:
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("ID yêu cầu không hợp lệ.")
        if row_id in requested:
            raise ValueError("ID yêu cầu bị lặp.")
        requested.add(row_id)
        if row_id not in by_id:
            raise ValueError("ID yêu cầu không tồn tại.")
        probabilities.append(zero_std_prob(by_id[row_id] / 8.0, G))
    if not probabilities:
        return 0.0
    return sum(probabilities) / len(probabilities)
