"""Split tasks and calibrate offline group sampling."""

import json
import math
from collections import deque

from rlvr.prompting import prompt_hash


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "(+*)":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == "-":
            unary = not tokens or tokens[-1][0] in ("(", "+", "-", "*")
            if unary:
                j = i + 1
                if j >= n or not ("0" <= expr[j] <= "9"):
                    raise ValueError(f"Invalid unary minus in expression: {expr!r}")
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("NUM", str(int(expr[i:j]))))
                i = j
            else:
                tokens.append(("-", "-"))
                i += 1
            continue
        if "0" <= ch <= "9":
            j = i + 1
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("NUM", str(int(expr[i:j]))))
            i = j
            continue
        raise ValueError(f"Unexpected character {ch!r} in expression: {expr!r}")
    return tokens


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
        raise TypeError("expr must be a str")
    tokens = _tokenize_expr(expr)
    if not tokens:
        raise ValueError("Empty expression")
    pos = 0

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            pos += 1
            right = parse_term()
            node = (op, node, right)
        return node

    def parse_term():
        nonlocal pos
        node = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            pos += 1
            right = parse_factor()
            node = ("*", node, right)
        return node

    def parse_factor():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"Unexpected end of expression: {expr!r}")
        tok_type, tok_val = tokens[pos]
        if tok_type == "NUM":
            pos += 1
            return ("NUM", tok_val)
        if tok_type == "(":
            pos += 1
            node = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError(f"Unclosed '(' in expression: {expr!r}")
            pos += 1
            return node
        raise ValueError(f"Unexpected token {tok_val!r} in expression: {expr!r}")

    def canonical(node) -> str:
        if node[0] == "NUM":
            return node[1]
        op, left_node, right_node = node
        left = canonical(left_node)
        right = canonical(right_node)
        if op in ("+", "*") and right < left:
            left, right = right, left
        return f"({left}{op}{right})"

    tree = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Trailing tokens in expression: {expr!r}")
    return canonical(tree)


_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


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
    heldout_set = set(heldout_families)
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Row id must be a non-empty str")
        if not isinstance(family, str) or not family:
            raise ValueError("Row family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Row prompt must be a list of message dicts")
        if split not in _SPLIT_PRIORITY:
            raise ValueError(f"Invalid split: {split!r}")
        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split == "heldout":
            raise ValueError(f"Non-heldout family {family!r} cannot have split 'heldout'")
        fp = expr_fingerprint(expr)
        p_hash = prompt_hash(prompt)
        canon_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((row_id, _SPLIT_PRIORITY[target_split], canon_json), row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, p_hash, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def _check_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int")
    return val


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    _check_int(G, "G")
    if G < 1:
        raise ValueError("G must be at least 1")
    return float((p ** G) + ((1.0 - p) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, int]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id: dict[str, int] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Row id must be a non-empty str")
        if row_id in by_id:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError("Row family must be a non-empty str")
        _check_int(c, "c")
        if not (0 <= c <= 8):
            raise ValueError("c must be in [0, 8]")
        if "n" in row:
            n_val = _check_int(row["n"], "n")
            if n_val != 8:
                raise ValueError("n must equal 8 when present")
        by_id[row_id] = c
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
    _check_int(n, "n")
    _check_int(lo, "lo")
    _check_int(hi, "hi")
    if n < 0 or not (0 <= lo <= hi <= 8):
        raise ValueError("Invalid n, lo, or hi")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    _validate_passrates(passrates)
    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Not enough eligible rows for requested n")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], deque()).append(row["id"])

    selected: list[str] = []
    family_names = sorted(by_family)
    while len(selected) < n:
        for fam in family_names:
            q = by_family[fam]
            if q:
                selected.append(q.popleft())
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
    _check_int(G, "G")
    if G < 1:
        raise ValueError("G must be at least 1")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    seen: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id in seen:
            raise ValueError(f"Invalid or duplicate task_id: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"Missing task_id: {task_id!r}")
        seen.add(task_id)
        probs.append(zero_std_prob(by_id[task_id] / 8.0, G))
    if not probs:
        return 0.0
    return sum(probs) / len(probs)
