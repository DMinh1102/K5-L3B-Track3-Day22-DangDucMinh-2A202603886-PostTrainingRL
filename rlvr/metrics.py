"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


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
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải khác rỗng và có cùng tập khóa ID.")
    if type(iters) is not int or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[float]] = defaultdict(list)
    for rid in sorted(a):
        if not _is_nonempty_str(rid):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        val_a, val_b, fam = a[rid], b[rid], families[rid]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError(f"Giá trị của {rid} phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ của {rid} phải là str khác rỗng.")
        by_family[fam].append(float(val_a) - float(val_b))

    family_deltas = [by_family[fam] for fam in sorted(by_family)]
    total_ids = len(a)
    point_est = sum(delta for group in family_deltas for delta in group) / total_ids

    rng = random.Random(seed)
    boot_means = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_est, boot_means[lo_idx], boot_means[hi_idx])


def _aggregate_group(pairs: list[tuple[list[dict], dict]], k_list: tuple[int, ...]) -> dict:
    all_rows = [row for sampled, greedy in pairs for row in (*sampled, greedy)]
    result = {}
    for k in k_list:
        result[f"pass_at_{k}"] = sum(
            pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k)
            for sampled, _ in pairs
        ) / len(pairs)
    result["greedy_accuracy"] = sum(greedy["correct"] for _, greedy in pairs) / len(pairs)
    n_rows = len(all_rows)
    result["format_rate"] = sum(1.0 for r in all_rows if r["formatted"]) / n_rows
    result["truncation_rate"] = sum(1.0 for r in all_rows if r["truncated"]) / n_rows
    result["mean_length"] = sum(r["length"] for r in all_rows) / n_rows
    return result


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
        raise ValueError("rows phải là list.")
    if isinstance(k_list, (str, bytes, dict)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là tuple hoặc list.")
    ks = tuple(k_list)
    if any(type(k) is not int or k <= 0 for k in ks) or len(ks) != len(set(ks)):
        raise ValueError("k_list phải chứa các int dương duy nhất.")
    if not rows:
        return {}

    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pair_families: dict[tuple[str, str], str] = {}
    seen_samples: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        rid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(rid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair_key = (ckpt, rid)
        if pair_key in pair_families and pair_families[pair_key] != fam:
            raise ValueError(f"Cặp {pair_key} có nhiều hơn một family.")
        pair_families[pair_key] = fam
        if sample_idx in seen_samples[pair_key]:
            raise ValueError(f"Trùng sample_idx {sample_idx} ở cặp {pair_key}.")
        seen_samples[pair_key].add(sample_idx)
        grouped[ckpt][rid].append(row)

    summary = {}
    for ckpt in sorted(grouped):
        ckpt_pairs: list[tuple[list[dict], dict]] = []
        by_family_pairs: dict[str, list[tuple[list[dict], dict]]] = defaultdict(list)

        for rid in sorted(grouped[ckpt]):
            pair_rows = grouped[ckpt][rid]
            sampled = [r for r in pair_rows if not r["greedy"]]
            greedy_rows = [r for r in pair_rows if r["greedy"]]
            if not sampled or len(greedy_rows) != 1:
                raise ValueError(f"Cặp {(ckpt, rid)} phải có ít nhất 1 mẫu thường và đúng 1 greedy.")
            if any(k > len(sampled) for k in ks):
                raise ValueError(f"k trong k_list vượt quá số mẫu thường của {(ckpt, rid)}.")
            pair = (sampled, greedy_rows[0])
            ckpt_pairs.append(pair)
            by_family_pairs[pair_families[(ckpt, rid)]].append(pair)

        ckpt_summary = _aggregate_group(ckpt_pairs, ks)
        ckpt_summary["by_family"] = {
            fam: _aggregate_group(by_family_pairs[fam], ks)
            for fam in sorted(by_family_pairs)
        }
        summary[ckpt] = ckpt_summary

    return summary
