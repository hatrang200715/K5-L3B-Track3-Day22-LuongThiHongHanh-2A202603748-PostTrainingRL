"""Verifier cho đầu ra dạng JSON có trường `net_quantity` (bonus S3).

Hợp đồng J1 — chặt hơn json.loads mặc định, chặn các ca khai thác phổ biến:
  1. Toàn bộ text phải là **một** giá trị JSON hợp lệ (chỉ dung sai whitespace
     hai đầu); json.loads mặc định chấp nhận NaN/Infinity nên bị chặn riêng.
  2. Phải là **object** JSON (dict), không phải mảng, số hay chuỗi.
  3. Chỉ được có đúng một khóa `net_quantity` — **khóa trùng bị loại** vì
     json.loads mặc định giữ giá trị cuối (model có thể giấu đáp án sai ở
     khóa trước rồi "vá" bằng khóa sau).
  4. Giá trị phải là **số nguyên JSON** đúng nghĩa: int thật, không phải
     bool (true/false là instance của int trong Python nên phải loại riêng),
     không phải chuỗi "12", không phải float 12.0, không phải null.
  5. Giá trị sau chuẩn hóa phải khớp `answer` — chuỗi số nguyên chuẩn C0
     ("0" hoặc "-?" + [1-9][0-9]*, chỉ chữ số ASCII).
"""

import json
import re

from rlvr.verifiers import _CANONICAL_INT

_KEY = "net_quantity"


class _DuplicateKeyError(ValueError):
    """Báo hiệu JSON object có khóa lặp lại."""


def _reject_duplicates(pairs):
    """object_pairs_hook: từ chối object có khóa trùng thay vì giữ khóa cuối."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"Khóa trùng trong JSON: {key!r}")
        result[key] = value
    return result


def _reject_constant(name):
    """parse_constant: NaN, Infinity, -Infinity không phải JSON chuẩn."""
    raise ValueError(f"Giá trị không hợp lệ trong JSON: {name}")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị `net_quantity` (int) nếu text đúng hợp đồng J1, ngược lại None.

    Tương tự `parse_final_line` của CP2: hàm trả None thay vì raise cho mọi
    ca không đạt hợp đồng, để Reward callback chỉ cần kiểm None.
    """
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicates,
                           parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {_KEY}:
        return None
    answer_value = value[_KEY]
    # bool là subclass của int trong Python — phải loại trước khi kiểm int.
    if isinstance(answer_value, bool) or not isinstance(answer_value, int):
        return None
    if not _CANONICAL_INT.fullmatch(str(answer_value)):
        return None
    return answer_value


def verify_json(text: str, answer: str) -> float:
    """Chấm hợp đồng J1. Trả 1.0 nếu khớp, 0.0 trong các ca còn lại.

    `answer` là chuỗi số nguyên chuẩn C0; sai kiểu đối số hoặc answer
    không chuẩn nhận 0.0 (không raise), giữ hành vi của `verify_integer`.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not _CANONICAL_INT.fullmatch(answer):
        return 0.0
    value = parse_json_answer(text)
    if value is None or str(value) != answer:
        return 0.0
    return 1.0
