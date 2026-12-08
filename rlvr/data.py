"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import math
import re

from rlvr.prompting import prompt_hash

_TOKEN_RE = re.compile(r"\s*(?:([0-9]+)|([()+\-*]))")


def _parse_expr(expr: str):
    """Parse an integer arithmetic expression into a binary tree or int."""
    tokens = []
    pos = 0
    length = len(expr)
    expect_operand = True

    while pos < length:
        if expr[pos].isspace():
            pos += 1
            continue
        if expect_operand and expr[pos] == "-":
            if pos + 1 >= length or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError(f"Biểu thức không hợp lệ tại vị trí {pos}: {expr!r}")
            pos += 1
            start = pos
            while pos < length and "0" <= expr[pos] <= "9":
                pos += 1
            tokens.append(("NUM", int("-" + expr[start:pos])))
            expect_operand = False
            continue
        match = _TOKEN_RE.match(expr, pos)
        if not match or match.start() != pos:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức tại vị trí {pos}: {expr!r}")
        num_str, sym = match.groups()
        pos = match.end()
        if num_str is not None:
            if not expect_operand:
                raise ValueError(f"Thiếu toán tử trong biểu thức: {expr!r}")
            tokens.append(("NUM", int(num_str)))
            expect_operand = False
        else:
            if sym == "(":
                if not expect_operand:
                    raise ValueError(f"Thiếu toán tử trước '(' trong biểu thức: {expr!r}")
                tokens.append(("(", "("))
                expect_operand = True
            elif sym == ")":
                if expect_operand:
                    raise ValueError(f"Ngoặc đóng không hợp lệ trong biểu thức: {expr!r}")
                tokens.append((")", ")"))
                expect_operand = False
            else:
                if expect_operand:
                    raise ValueError(f"Toán tử '{sym}' không hợp lệ trong biểu thức: {expr!r}")
                tokens.append(("OP", sym))
                expect_operand = True

    if not tokens or expect_operand:
        raise ValueError(f"Biểu thức không hoàn chỉnh: {expr!r}")

    idx = 0

    def parse_add_sub():
        nonlocal idx
        node = parse_mul()
        while idx < len(tokens) and tokens[idx][0] == "OP" and tokens[idx][1] in ("+", "-"):
            op = tokens[idx][1]
            idx += 1
            right = parse_mul()
            node = (op, node, right)
        return node

    def parse_mul():
        nonlocal idx
        node = parse_primary()
        while idx < len(tokens) and tokens[idx][0] == "OP" and tokens[idx][1] == "*":
            idx += 1
            right = parse_primary()
            node = ("*", node, right)
        return node

    def parse_primary():
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"Biểu thức kết thúc sớm: {expr!r}")
        kind, val = tokens[idx]
        if kind == "NUM":
            idx += 1
            return val
        if kind == "(":
            idx += 1
            node = parse_add_sub()
            if idx >= len(tokens) or tokens[idx][0] != ")":
                raise ValueError(f"Thiếu ')' trong biểu thức: {expr!r}")
            idx += 1
            return node
        raise ValueError(f"Token không mong đợi trong biểu thức: {expr!r}")

    tree = parse_add_sub()
    if idx != len(tokens):
        raise ValueError(f"Dư token sau khi parse biểu thức: {expr!r}")
    return tree


def _canonical_expr(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left_s = _canonical_expr(left)
    right_s = _canonical_expr(right)
    if op in ("+", "*") and left_s > right_s:
        left_s, right_s = right_s, left_s
    return f"({left_s}{op}{right_s})"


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
        raise TypeError("expr phải là chuỗi str.")
    return _canonical_expr(_parse_expr(expr))


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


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
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("rows phải là list và heldout_families phải là tập tên họ.")
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
    heldout_set = set(heldout_families)
    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        rid = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")
        if not _is_nonempty_str(rid) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError("prompt phải là danh sách dict message.")
        if raw_split not in valid_splits:
            raise ValueError(f"split không hợp lệ: {raw_split!r}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in ("train_pool", "dev"):
                raise ValueError(f"Họ ngoài heldout_families không thể có split {raw_split!r}.")
            target_split = raw_split
        try:
            phash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng không thể tuần tự hóa JSON.") from exc
        prepared.append((rid, split_priority[target_split], split_priority[raw_split], canonical_json, target_split, phash, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    seen_ids = set()
    seen_prompts = set()
    seen_fps = set()
    result = {"train_pool": [], "dev": [], "heldout": []}

    for rid, _, _, _, target_split, phash, fp, row in prepared:
        if rid in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(rid)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    p_f = float(p)
    return float(p_f ** G + (1.0 - p_f) ** G)


def _validate_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(rid) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if rid in by_id:
            raise ValueError(f"ID bị lặp trong passrates: {rid}")
        if type(c) is not int or not (0 <= c <= 8):
            raise ValueError(f"c phải là int trong [0, 8]: {c!r}")
        if "n" in row:
            n_val = row["n"]
            if type(n_val) is not int or n_val != 8:
                raise ValueError(f"n nếu có phải bằng 8: {n_val!r}")
        by_id[rid] = (family, c)
    return by_id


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
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")

    by_id = _validate_passrates(passrates)
    eligible = [(abs(c - 4), rid, family) for rid, (family, c) in by_id.items() if lo <= c <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (item[0], item[1]))
    if not per_family:
        return [item[1] for item in eligible[:n]]

    grouped: dict[str, deque[str]] = defaultdict(deque)
    for _, rid, family in eligible:
        grouped[family].append(rid)

    family_names = sorted(grouped)
    selected = []
    while len(selected) < n:
        for family in family_names:
            queue = grouped[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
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
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    by_id = _validate_passrates(passrates)
    seen = set()
    probs = []
    for rid in ids:
        if not _is_nonempty_str(rid):
            raise ValueError("Mỗi id trong ids phải là str khác rỗng.")
        if rid in seen:
            raise ValueError(f"ID bị lặp trong ids: {rid}")
        if rid not in by_id:
            raise ValueError(f"ID không có trong passrates: {rid}")
        seen.add(rid)
        _, c = by_id[rid]
        probs.append(zero_std_prob(c / 8.0, G))
    if not probs:
        return 0.0
    return sum(probs) / len(probs)
