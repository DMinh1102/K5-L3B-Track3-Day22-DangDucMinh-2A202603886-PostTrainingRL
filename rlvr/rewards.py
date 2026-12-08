"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _extract_contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    contents = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1 or not isinstance(item[0], dict):
            raise ValueError("Mỗi completion phải là list một message dict.")
        content = item[0].get("content")
        if not isinstance(content, str):
            raise ValueError("content của message phải là str.")
        contents.append(content)
    return contents


def _validate_token_batches(completion_ids) -> None:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    for ids in completion_ids:
        if not isinstance(ids, list) or any(type(tok) is not int or tok < 0 for tok in ids):
            raise ValueError("Mỗi phần tử trong completion_ids phải là list token ID int không âm.")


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
    contents = _extract_contents(completions)
    if not isinstance(answer, list) or any(not isinstance(ans, str) for ans in answer):
        raise ValueError("answer phải là list chuỗi str.")
    _validate_token_batches(completion_ids)
    if not (len(contents) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer và completion_ids phải có cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")

    eos_set = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        if type(eos_token_id) is not int or eos_token_id < 0:
            raise ValueError("eos_token_id phải là int không âm hoặc None.")
        eos_set.add(eos_token_id)

    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple, set)):
            raise ValueError("eos_token_ids phải là list token ID hoặc None.")
        for tok in eos_token_ids:
            if type(tok) is not int or tok < 0:
                raise ValueError("Mỗi EOS token ID phải là int không âm.")
            eos_set.add(tok)

    scores = []
    for text, ans, ids in zip(contents, answer, completion_ids, strict=True):
        truncated = len(ids) >= max_len and eos_set.isdisjoint(ids)
        scores.append(verify_final_line(text, ans, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    contents = _extract_contents(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if type(cache) is not int or not (1 <= cache <= max_len):
        raise ValueError("cache phải là int thỏa 1 <= cache <= max_len.")
    _validate_token_batches(completion_ids)

    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append((start - length) / cache)
    return penalties
