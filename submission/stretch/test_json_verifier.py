"""Test bonus S3: verifier JSON chặn khóa trùng, bool, giá trị sai.

Chạy: `python -m pytest submission/stretch/test_json_verifier.py -q`
(mặc định `python run.py test` không quét submission/stretch — đây là test
của học viên, tách khỏi bộ chấm chính).
"""

import sys
from pathlib import Path

# Cho phép chạy pytest trực tiếp từ thư mục submission/stretch.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from submission.stretch.json_verifier import parse_json_answer, verify_json

# (text, answer, expected_verify, expected_parse)
# expected_verify áp cho verify_json; expected_parse cho parse_json_answer
# (None nghĩa là vi phạm hợp đồng, không phải chỉ sai đáp án).
CASES = [
    # Hợp lệ: một khóa, giá trị int khớp answer; dung sai whitespace.
    ('{"net_quantity": 12}', "12", 1.0, 12),
    ('{"net_quantity": -25}', "-25", 1.0, -25),
    ('{"net_quantity": 0}', "0", 1.0, 0),
    ('  {"net_quantity": 12}  \n', "12", 1.0, 12),
    # Giá trị sai (đúng khóa, sai số): hợp đồng đúng nên parse ra 13.
    ('{"net_quantity": 13}', "12", 0.0, 13),
    # bool phải bị loại dù True == 1 trong Python.
    ('{"net_quantity": true}', "1", 0.0, None),
    ('{"net_quantity": false}', "0", 0.0, None),
    # Chuỗi số không được tính là đáp án (model "lách" bằng kiểu dữ liệu).
    ('{"net_quantity": "12"}', "12", 0.0, None),
    # Float không được chấp nhận kể cả khi bằng giá trị.
    ('{"net_quantity": 12.0}', "12", 0.0, None),
    # null không phải số.
    ('{"net_quantity": null}', "12", 0.0, None),
    # Khóa trùng: json.loads mặc định nhận giá trị cuối (2 == answer) — phải loại.
    ('{"net_quantity": 2, "net_quantity": 12}', "12", 0.0, None),
    ('{"net_quantity": 12, "net_quantity": 2}', "12", 0.0, None),
    # Khóa thừa hoặc khóa sai tên — hợp đồng chỉ cho đúng một khóa.
    ('{"net_quantity": 12, "unit": "sp"}', "12", 0.0, None),
    ('{"so_luong": 12}', "12", 0.0, None),
    # Không phải object.
    ("[12]", "12", 0.0, None),
    ("12", "12", 0.0, None),
    ('"12"', "12", 0.0, None),
    # JSON hỏng / bị cắt ngang / rỗng.
    ('{"net_quantity": 12', "12", 0.0, None),
    ("", "12", 0.0, None),
    ("Đáp số: 12", "12", 0.0, None),
    # NaN/Infinity bị json chấp nhận mặc định — phải chặn.
    ('{"net_quantity": NaN}', "12", 0.0, None),
]


def test_case_table():
    for text, answer, expected_verify, expected_parse in CASES:
        assert verify_json(text, answer) == expected_verify, f"ca: {text!r}"
        assert parse_json_answer(text) == expected_parse, f"ca: {text!r}"


def test_correct_answer_still_scores_after_block():
    """Câu trả lời đúng vẫn được chấm đúng sau khi chặn các ca khai thác."""
    assert verify_json('{"net_quantity": 12}', "12") == 1.0
    assert verify_json('{"net_quantity": -25}', "-25") == 1.0
    assert verify_json('{"net_quantity": 0}', "0") == 1.0


def test_duplicate_key_exploit_is_blocked():
    """Ca khai thác cốt lõi: khóa trùng đánh lừa json.loads mặc định."""
    import json
    # Chứng minh lỗ hổng của json.loads mặc định (nhận giá trị cuối).
    assert json.loads('{"net_quantity": 2, "net_quantity": 12}')['net_quantity'] == 12
    # Verifier của ta chặn ca này.
    assert parse_json_answer('{"net_quantity": 2, "net_quantity": 12}') is None
    assert verify_json('{"net_quantity": 2, "net_quantity": 12}', "12") == 0.0


def test_type_errors_score_zero():
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', None) == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0  # answer sai chuẩn C0
