"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _check_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int")
    return val


def _check_finite(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    return float(val)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    _check_int(n, "n")
    _check_int(c, "c")
    _check_int(k, "k")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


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
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b, and families must be non-empty with identical keys")
    _check_int(iters, "iters")
    if iters < 1:
        raise ValueError("iters must be positive")
    _check_int(seed, "seed")

    by_family: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for task_id in sorted(a):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("IDs must be non-empty strings")
        fam = families[task_id]
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strings")
        delta = _check_finite(a[task_id], "a") - _check_finite(b[task_id], "b")
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append((task_id, delta))

    grouped_deltas = [[d for _, d in by_family[fam]] for fam in sorted(by_family)]
    n_total = len(all_deltas)
    point_est = sum(all_deltas) / n_total

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for fam_deltas in grouped_deltas:
            m = len(fam_deltas)
            for _ in range(m):
                total += fam_deltas[rng.randrange(m)]
        boot_means.append(total / n_total)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return point_est, boot_means[lo_idx], boot_means[hi_idx]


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
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence")
    ks: list[int] = []
    for k in k_list:
        _check_int(k, "k")
        if k < 1 or k in ks:
            raise ValueError("k_list must contain unique positive ints")
        ks.append(k)

    if not rows:
        return {}

    by_ckpt: dict[str, dict[str, list[dict]]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be a non-empty str")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id must be a non-empty str")

        sample_idx = _check_int(row.get("sample_idx"), "sample_idx")
        if sample_idx < 0:
            raise ValueError("sample_idx must be non-negative")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bools")
        correct = _check_int(row.get("correct"), "correct")
        if correct not in (0, 1):
            raise ValueError("correct must be 0 or 1")
        length = _check_int(row.get("length"), "length")
        if length < 0:
            raise ValueError("length must be non-negative")

        pair = (ckpt, task_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError("Inconsistent family for (checkpoint, id)")
        pair_families[pair] = fam
        seen_idx = pair_sample_idxs.setdefault(pair, set())
        if sample_idx in seen_idx:
            raise ValueError("Duplicate sample_idx for (checkpoint, id)")
        seen_idx.add(sample_idx)

        by_ckpt.setdefault(ckpt, {}).setdefault(task_id, []).append(row)

    max_k = max(ks)
    for ckpt, tasks in by_ckpt.items():
        for task_id, task_rows in tasks.items():
            greedy_count = sum(1 for r in task_rows if r["greedy"])
            sampled_count = len(task_rows) - greedy_count
            if greedy_count != 1 or sampled_count < 1:
                raise ValueError(f"Pair ({ckpt}, {task_id}) must have 1 greedy and >=1 sampled")
            if max_k > sampled_count:
                raise ValueError(f"k={max_k} exceeds sampled_count={sampled_count}")

    def _agg(tasks_subset: dict[str, list[dict]]) -> dict:
        all_rows = [r for tr in tasks_subset.values() for r in tr]
        n_tasks = len(tasks_subset)
        out = {}
        for k in ks:
            total_p = 0.0
            for tr in tasks_subset.values():
                sampled = [r for r in tr if not r["greedy"]]
                total_p += pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k)
            out[f"pass_at_{k}"] = total_p / n_tasks
        greedy_rows = [r for r in all_rows if r["greedy"]]
        out["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        out["format_rate"] = sum(1 for r in all_rows if r["formatted"]) / len(all_rows)
        out["truncation_rate"] = sum(1 for r in all_rows if r["truncated"]) / len(all_rows)
        out["mean_length"] = sum(r["length"] for r in all_rows) / len(all_rows)
        return out

    result = {}
    for ckpt in sorted(by_ckpt):
        tasks = by_ckpt[ckpt]
        ckpt_summary = _agg(tasks)
        fam_groups: dict[str, dict[str, list[dict]]] = {}
        for task_id, task_rows in tasks.items():
            fam = pair_families[(ckpt, task_id)]
            fam_groups.setdefault(fam, {})[task_id] = task_rows
        ckpt_summary["by_family"] = {fam: _agg(fam_groups[fam]) for fam in sorted(fam_groups)}
        result[ckpt] = ckpt_summary
    return result
