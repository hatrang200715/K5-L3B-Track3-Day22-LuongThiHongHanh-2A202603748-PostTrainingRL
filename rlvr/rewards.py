"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import is_truncated, parse_final_line, verify_final_line


def _validate_batch(completions, answer, completion_ids) -> None:
    """Kiểm tra ba list cùng độ dài và cấu trúc completion hội thoại."""
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("completions, answer và completion_ids phải là list.")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("Ba list phải cùng độ dài.")
    for completion in completions:
        if not isinstance(completion, list) or not completion:
            raise ValueError("Mỗi completion là list gồm ít nhất một message.")
        for message in completion:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError("Mỗi message là dict có content kiểu str.")


def _validate_token_ids(ids) -> None:
    if not isinstance(ids, list) or not all(
        isinstance(token, int) and not isinstance(token, bool) and token >= 0
        for token in ids
    ):
        raise ValueError("Mỗi completion cần list token ID là int không âm, không nhận bool.")


def _collect_eos(kwargs) -> set[int]:
    """Hợp các EOS từ eos_token_id và eos_token_ids, bỏ giá trị None."""
    eos: set[int] = set()
    single = kwargs.get("eos_token_id")
    if single is not None:
        if isinstance(single, bool) or not isinstance(single, int) or single < 0:
            raise ValueError("eos_token_id phải là int không âm hoặc None.")
        eos.add(single)
    multiple = kwargs.get("eos_token_ids")
    if multiple is not None:
        if not isinstance(multiple, list):
            raise ValueError("eos_token_ids phải là list hoặc None.")
        for token in multiple:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError("eos_token_ids chỉ gồm int không âm.")
            eos.add(token)
    return eos


def _truncated(ids, max_len: int, eos: set[int]) -> bool:
    """Thiếu mọi EOS đã khai báo và chạm giới hạn thì coi là bị cắt."""
    return len(ids) >= max_len and not any(token in eos for token in ids)


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    # Pseudo-code
    # 1. Kiểm tra ba list cùng độ dài và cấu trúc completion -> ValueError.
    # 2. eos = hợp của eos_token_id và eos_token_ids trong kwargs (bỏ None).
    # 3. Với mỗi (completion, ans, ids):
    #        text = completion[0]["content"]
    #        truncated = len(ids) >= max_len và không có EOS nào trong ids
    #        điểm = verify_final_line(text, ans, truncated)
    # 4. return list điểm (float), đúng thứ tự batch.
    _validate_batch(completions, answer, completion_ids)
    max_len = kwargs.get("max_len", 128)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương, không nhận bool.")
    eos = _collect_eos(kwargs)
    scores: list[float] = []
    for completion, ans, ids in zip(completions, answer, completion_ids):
        _validate_token_ids(ids)
        truncated = _truncated(ids, max_len, eos)
        text = completion[0]["content"]
        scores.append(verify_final_line(text, ans, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    # Pseudo-code
    # 1. Kiểm tra cấu trúc completion như correctness_reward.
    # 2. Mỗi completion: 0.1 nếu parse_final_line(content) không phải None, ngược lại 0.0
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    for completion in completions:
        if not isinstance(completion, list) or not completion:
            raise ValueError("Mỗi completion là list gồm ít nhất một message.")
        for message in completion:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError("Mỗi message là dict có content kiểu str.")
    return [0.1 if parse_final_line(completion[0]["content"]) is not None else 0.0
            for completion in completions]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra max_len, cache, token ID -> ValueError.
    # 2. start = max_len - cache
    # 3. Với mỗi list ids, L = len(ids):
    #        L <= start      -> 0.0
    #        start < L < max_len -> giảm tuyến tính từ 0 về -1
    #        L >= max_len    -> -1.0
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương, không nhận bool.")
    if isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len:
        raise ValueError("cache phải là int với 1 <= cache <= max_len, không nhận bool.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token ID.")
    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length < max_len:
            penalties.append(-(length - start) / cache)
        else:
            penalties.append(-1.0)
    return penalties
