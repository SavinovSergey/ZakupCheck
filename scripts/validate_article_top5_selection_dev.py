#!/usr/bin/env python3
"""Stress-test the dev top-5 article selection and audit overlapping query texts."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_condition import article_metrics  # noqa: E402
from scripts.analyze_article_top5_headroom_dev import weighted_fixed_top3  # noqa: E402

QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
RANKINGS = ROOT / "data/analysis/article_dense_reserve_dev.json"
FROZEN = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
BM25_VIEWS = ROOT / "data/analysis/article_bm25_query_views_dev.json"
DETAILS = ROOT / "data/analysis/article_top5_validation_dev.json"
REPORT = ROOT / "evals/reports/article_top5_validation_dev.md"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
RRF_K = 30
NGRAM = 4
SEED = 20261008
BOOTSTRAP_ROUNDS = 5000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(gold: list[str], ranking: list[str]) -> dict[str, float]:
    result = article_metrics(gold, ranking, k=5)
    result["all"] = float(result["recall"] == 1)
    return result


def bm25_restricted_selection(
    ranking: list[str], dense: list[str], bm25: list[str], *, cutoff: int, margin: float
) -> list[str]:
    """Promote only a strong BM25 candidate when it beats an unprotected slot."""
    dense_ranks = {article: i + 1 for i, article in enumerate(dense)}
    bm25_ranks = {article: i + 1 for i, article in enumerate(bm25)}
    evidence = lambda article: 0.5 / (30 + dense_ranks[article]) + 1 / (30 + bm25_ranks[article])
    head = ranking[:5].copy()
    protected = set(ranking[:3]) | {dense[0]}
    while True:
        inside = [article for article in head[3:] if article not in protected]
        outside = [article for article in ranking[:10] if article not in head and bm25_ranks[article] <= cutoff]
        if not inside or not outside:
            break
        weakest = min(inside, key=lambda article: (evidence(article), -ranking.index(article)))
        strongest = max(outside, key=lambda article: (evidence(article), -ranking.index(article)))
        if evidence(strongest) - evidence(weakest) <= margin:
            break
        head[head.index(weakest)] = strongest
    return head + [article for article in ranking[:10] if article not in head] + ranking[10:]


def mean_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    return {key: statistics.mean(item[key] for item in items) for key in ("hit", "recall", "ndcg", "all")}


def shingles(text: str) -> set[tuple[str, ...]]:
    words = [token for token in re.findall(r"[а-яёa-z0-9]+", text.casefold()) if len(token) > 1]
    return set(zip(*(words[i:] for i in range(NGRAM))))


def components(rows: list[dict], threshold: float) -> list[list[str]]:
    """Union source groups and near-duplicate arguments, without consulting gold."""
    parent = {row["case_id"]: row["case_id"] for row in rows}

    def root(value: str) -> str:
        while value != parent[value]:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(a: str, b: str) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_group = {}
    for row in rows:
        group = row["case_group_id"]
        if group in by_group:
            union(row["case_id"], by_group[group])
        else:
            by_group[group] = row["case_id"]
    sets = {row["case_id"]: shingles(row["blind"]) for row in rows}
    for i, left in enumerate(rows):
        a = left["case_id"]
        for right in rows[i + 1:]:
            b = right["case_id"]
            overlap = len(sets[a] & sets[b])
            if overlap and overlap / len(sets[a] | sets[b]) >= threshold:
                union(a, b)
    groups: dict[str, list[str]] = {}
    for row in rows:
        case_id = row["case_id"]
        groups.setdefault(root(case_id), []).append(case_id)
    return sorted((sorted(ids) for ids in groups.values()), key=lambda ids: ids[0])


def direct_cross_split_near_duplicates(rows: list[dict], threshold: float) -> dict[str, int]:
    dev = [row for row in rows if row["split"] == "dev"]
    holdout = [row for row in rows if row["split"] == "holdout"]
    sets = {row["case_id"]: shingles(row["blind"]) for row in rows}
    matched_dev, matched_holdout = set(), set()
    for left in dev:
        a = left["case_id"]
        for right in holdout:
            b = right["case_id"]
            overlap = len(sets[a] & sets[b])
            if overlap and overlap / len(sets[a] | sets[b]) >= threshold:
                matched_dev.add(a)
                matched_holdout.add(b)
    return {"dev": len(matched_dev), "holdout": len(matched_holdout)}


def grouped_bootstrap(
    groups: list[list[str]], values: dict[str, dict[str, dict[str, float]]]
) -> dict[str, dict[str, float]]:
    rng = random.Random(SEED)
    sorted_groups = sorted(groups, key=lambda group: group[0])
    keys = ("hit", "recall", "ndcg", "all")
    samples = {key: [] for key in keys}
    for _ in range(BOOTSTRAP_ROUNDS):
        drawn = rng.choices(sorted_groups, k=len(sorted_groups))
        ids = [case_id for group in drawn for case_id in group]
        for key in keys:
            samples[key].append(statistics.mean(
                values[case_id]["0.5"][key] - values[case_id]["baseline"][key]
                for case_id in ids
            ))
    result = {}
    for key in keys:
        distribution = sorted(samples[key])
        result[key] = {
            "lower_95": distribution[int(0.025 * BOOTSTRAP_ROUNDS)],
            "upper_95": distribution[int(0.975 * BOOTSTRAP_ROUNDS)],
        }
    return result


def analyze() -> dict:
    all_rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    dev = sorted((row for row in all_rows if row["split"] == "dev"), key=lambda row: row["case_id"])
    holdout = [row for row in all_rows if row["split"] == "holdout"]
    saved = json.loads(RANKINGS.read_text(encoding="utf-8"))
    dense = json.loads(FROZEN.read_text(encoding="utf-8"))
    bm25 = json.loads(BM25_VIEWS.read_text(encoding="utf-8"))
    ids = {row["case_id"] for row in dev}
    if len(all_rows) != 189 or len(dev) != 139 or len(holdout) != 50 or ids != set(saved["rankings"]):
        raise ValueError("Expected the frozen 139/50 split and matching dev ranking IDs")
    if ids != set(dense["cases"]) or ids != set(bm25["rankings"]):
        raise ValueError("Dense/BM25 ranking IDs differ")
    if (sha256(QUERIES) != saved["queries_sha256"] or
            sha256(FROZEN) != saved["frozen_sha256"] or
            sha256(BM25_VIEWS) != saved["bm25_views_sha256"]):
        raise ValueError("Input fingerprints differ")

    values = {}
    changed_cases = []
    gains, losses = [], []
    restricted = {"bm25_top3": {"scores": [], "changed": 0, "gains": [], "losses": []},
                  "bm25_top3_margin_0.001": {"scores": [], "changed": 0, "gains": [], "losses": []}}
    for row in dev:
        case_id = row["case_id"]
        ranking = saved["rankings"][case_id]["new_3_1_tail5"]
        gold = row["gold_articles"]
        dense_ranking = dense["cases"][case_id]["dense"]
        bm25_ranking = bm25["rankings"][case_id]["full_bm25"]
        values[case_id] = {"baseline": score(gold, ranking)}
        for weight in WEIGHTS:
            candidate = weighted_fixed_top3(
                ranking, dense_ranking, bm25_ranking, dense_weight=weight, k=RRF_K
            )
            if candidate[:3] != ranking[:3] or set(candidate[:10]) != set(ranking[:10]):
                raise ValueError(f"Candidate changes frozen top-3/top-10: {case_id}")
            values[case_id][str(weight)] = score(gold, candidate)
            if weight == 1.0 and candidate[:5] != ranking[:5]:
                raise ValueError(f"Equal-weight replay does not match baseline: {case_id}")
            if weight != 0.5:
                continue
            if set(candidate[:5]) != set(ranking[:5]):
                changed_cases.append(case_id)
            gold_set = {f"art.{article}" for article in gold}
            gains.extend((case_id, article) for article in gold_set & (set(candidate[:5]) - set(ranking[:5])))
            losses.extend((case_id, article) for article in gold_set & (set(ranking[:5]) - set(candidate[:5])))
        for name, margin in (("bm25_top3", 0.0), ("bm25_top3_margin_0.001", 0.001)):
            alternative = bm25_restricted_selection(
                ranking, dense_ranking, bm25_ranking, cutoff=3, margin=margin
            )
            if alternative[:3] != ranking[:3] or set(alternative[:10]) != set(ranking[:10]):
                raise ValueError(f"Restricted candidate changes frozen top-3/top-10: {case_id}")
            alternative_result = restricted[name]
            alternative_result["scores"].append(score(gold, alternative))
            alternative_result["changed"] += set(alternative[:5]) != set(ranking[:5])
            gold_set = {f"art.{article}" for article in gold}
            alternative_result["gains"].extend(
                (case_id, article) for article in gold_set & (set(alternative[:5]) - set(ranking[:5]))
            )
            alternative_result["losses"].extend(
                (case_id, article) for article in gold_set & (set(ranking[:5]) - set(alternative[:5]))
            )

    metrics = {name: mean_metrics([values[case_id][name] for case_id in sorted(ids)])
               for name in ("baseline", *(str(weight) for weight in WEIGHTS))}
    for key, actual in metrics["baseline"].items():
        expected = saved["metrics"]["new_3_1_tail5"]["5"][key]
        if abs(actual - (expected / len(dev) if key in ("hit", "all") else expected)) > 1e-12:
            raise ValueError(f"Baseline metric mismatch: {key}")

    dev_groups = components(dev, threshold=0.7)
    selected = Counter()
    out_of_group = {}
    for group in dev_groups:
        held = set(group)
        train = [case_id for case_id in ids if case_id not in held]
        chosen = max(WEIGHTS, key=lambda weight: (
            statistics.mean(values[case_id][str(weight)]["recall"] for case_id in train),
            statistics.mean(values[case_id][str(weight)]["ndcg"] for case_id in train),
            -abs(weight - 1),
        ))
        selected[str(chosen)] += 1
        for case_id in group:
            out_of_group[case_id] = values[case_id][str(chosen)]
    if set(out_of_group) != ids:
        raise ValueError("Out-of-group predictions do not cover dev")
    group_macro = {
        name: {key: statistics.mean(statistics.mean(values[case_id][name][key] for case_id in group)
                                     for group in dev_groups)
               for key in ("hit", "recall", "ndcg", "all")}
        for name in ("baseline", "0.5")
    }

    mixed = []
    for group in components(all_rows, threshold=0.7):
        members = [row for row in all_rows if row["case_id"] in set(group)]
        splits = {row["split"] for row in members}
        if len(splits) > 1:
            mixed.append({"dev": sorted(row["case_id"] for row in members if row["split"] == "dev"),
                          "holdout": sorted(row["case_id"] for row in members if row["split"] == "holdout")})
    return {
        "input_sha256": {"queries": sha256(QUERIES), "rankings": sha256(RANKINGS)},
        "dev_cases": len(dev),
        "holdout_cases": len(holdout),
        "dev_components": len(dev_groups),
        "dev_component_sizes": dict(sorted(Counter(len(group) for group in dev_groups).items())),
        "metrics_at_5": metrics,
        "candidate_membership_changed_cases": len(changed_cases),
        "candidate_changed_case_ids": changed_cases,
        "candidate_gains": sorted(gains),
        "candidate_losses": sorted(losses),
        "restricted_variants": {
            name: {"metrics": mean_metrics(value["scores"]),
                   "membership_changed_cases": value["changed"],
                   "gains": sorted(value["gains"]), "losses": sorted(value["losses"])}
            for name, value in restricted.items()
        },
        "group_macro": group_macro,
        "leave_one_component_out": {
            "selected_weight_counts": dict(selected),
            "metrics": mean_metrics(list(out_of_group.values())),
        },
        "cluster_bootstrap_delta": grouped_bootstrap(dev_groups, values),
        "direct_cross_split_near_duplicates": direct_cross_split_near_duplicates(all_rows, threshold=0.7),
        "cross_split_near_duplicate_components": mixed,
    }


def report(data: dict) -> str:
    metrics = data["metrics_at_5"]
    base, candidate = metrics["baseline"], metrics["0.5"]
    mixed = data["cross_split_near_duplicate_components"]
    n_dev = len({case_id for group in mixed for case_id in group["dev"]})
    n_holdout = len({case_id for group in mixed for case_id in group["holdout"]})
    direct = data["direct_cross_split_near_duplicates"]
    lines = [
        "# Проверка выбора статей в top-5 по группам · dev", "",
        "Исходный top-10: `new_3_1_tail5` на 139 `dev`-кейсах. Правило сохраняет "
        "первые три позиции и dense №1, а свободные места до top-5 выбирает по "
        "`w/(30 + dense_rank) + 1/(30 + BM25_rank)` среди исходного top-10. "
        "Gold не участвует в выборе кандидатов. `holdout`-метрики не вычислялись.", "",
        "**Примечание к разметке:** после этого замороженного расчёта два кейса "
        "исключены и в шести исправлен набор gold-статей. Таблицы ниже "
        "воспроизводят историческую оценку на 139 кейсах. Основные показатели "
        "на 137 проверенных кейсах и диагностика по чанкам находятся "
        "[в итоговом отчёте по dev](article_selection_dev_final.md).", "",
        "## Чувствительность к весу", "",
        "| Вес dense w | Hit@5 | Recall@5 | NDCG@5 | All@5 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for weight in WEIGHTS:
        value = metrics[str(weight)]
        lines.append(f"| {weight:g} | {value['hit']*139:.0f}/139 | {value['recall']:.4f} | "
                     f"{value['ndcg']:.4f} | {value['all']*139:.0f}/139 |")
    lines += ["",
        "`w=1` покейсово воспроизводит исходный top-5. При `w=0.5` Hit@5 "
        f"{base['hit']*139:.0f} → {candidate['hit']*139:.0f}, Recall@5 "
        f"{base['recall']:.4f} → {candidate['recall']:.4f}, All@5 "
        f"{base['all']*139:.0f} → {candidate['all']*139:.0f}. "
        f"Изменён состав top-5 в {data['candidate_membership_changed_cases']}/139 кейсах; "
        f"gold-прибавлений {len(data['candidate_gains'])}, потерь {len(data['candidate_losses'])}. "
        "Шесть прибавлений — ст. 42 ×3, ст. 31 ×2, ст. 14 ×1. Большое число "
        "перестановок по сравнению с шестью gold-прибавлениями повышает риск "
        "неучтённых потерь на других данных.", "",
        "## Более осторожные перестановки", "",
        "Для контроля масштаба изменений проверены два варианта: поднимать из "
        "мест 6–10 только статью с BM25-рангом ≤3, когда её взвешенная оценка "
        "выше оценки незакреплённой статьи на местах 4–5; отдельно — требовать "
        "преимущество больше 0.001. Top-3 и dense №1 всегда сохраняются.", "",
        "| Выбор мест 4–5 | Изменено кейсов | Gold +/− | Hit@5 | Recall@5 | All@5 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Вся взвешенная перестановка | {data['candidate_membership_changed_cases']} | "
        f"{len(data['candidate_gains'])}/{len(data['candidate_losses'])} | "
        f"{candidate['hit']*139:.0f}/139 | {candidate['recall']:.4f} | {candidate['all']*139:.0f}/139 |",
    ]
    for name, label in (("bm25_top3", "BM25 ≤3"),
                        ("bm25_top3_margin_0.001", "BM25 ≤3, преимущество >0.001")):
        value = data["restricted_variants"][name]
        m = value["metrics"]
        lines.append(f"| {label} | {value['membership_changed_cases']} | "
                     f"{len(value['gains'])}/{len(value['losses'])} | "
                     f"{m['hit']*139:.0f}/139 | {m['recall']:.4f} | {m['all']*139:.0f}/139 |")
    lines += ["",
        "Ограничение до BM25 top-3 почти сохраняет выигрыш, меняя меньше "
        "кейсов. Порог 0.001 ещё уменьшает число перестановок, но он также "
        "подобран после просмотра `dev`; это сравнение вариантов, не подтверждение "
        "переносимости на новых данных.", "",
        "## Проверка зависимости кейсов", "",
        f"Для `dev` объединены одинаковые `case_group_id` и близкие полные доводы "
        f"`blind` (Jaccard множеств словесных 4-грамм ≥0.7): "
        f"{data['dev_components']} компонент из 139 кейсов. Все шесть выигрышей "
        "в разных компонентах. Это эвристика близости текстов, а не ручная "
        "классификация дублей.", "",
        "| Усреднение | Recall@5 исходный | Recall@5 w=0.5 | Разница |",
        "|---|---:|---:|---:|",
        f"| По кейсам | {base['recall']:.4f} | {candidate['recall']:.4f} | "
        f"{candidate['recall']-base['recall']:+.4f} |",
        f"| Сначала по компонентам, затем между ними | "
        f"{data['group_macro']['baseline']['recall']:.4f} | "
        f"{data['group_macro']['0.5']['recall']:.4f} | "
        f"{data['group_macro']['0.5']['recall']-data['group_macro']['baseline']['recall']:+.4f} |", "",
        "В проверке leave-one-component-out вес выбирался на остальных компонентах "
        "из сетки `{0, 0.25, 0.5, 0.75, 1}` по Recall@5, затем NDCG@5. "
        f"`w=0.5` выбран в {data['leave_one_component_out']['selected_weight_counts'].get('0.5', 0)} "
        f"из {data['dev_components']} исключений. Это показывает устойчивость "
        "выбора веса к удалению одного компонента, но не даёт независимую "
        "оценку: семейство правил уже было придумано после просмотра `dev`.", "",
        "95% описательные интервалы для разницы `w=0.5 − baseline` при "
        "парном bootstrap по компонентам (5000 повторов, seed 20261008):", "",
        "| Метрика | Разница | 95% интервал |", "|---|---:|---:|",
    ]
    for key, label in (("hit", "Hit@5"), ("recall", "Recall@5"), ("ndcg", "NDCG@5"), ("all", "All@5")):
        ci = data["cluster_bootstrap_delta"][key]
        lines.append(f"| {label} | {candidate[key]-base[key]:+.4f} | "
                     f"[{ci['lower_95']:+.4f}; {ci['upper_95']:+.4f}] |")
    lines += ["",
        "## Пересечение с holdout по тексту", "",
        f"При том же пороге близости обнаружено **{len(mixed)} компонент**, "
        f"содержащих одновременно `dev` и `holdout`: {direct['dev']} `dev`-кейсов и "
        f"{direct['holdout']} `holdout`-кейсов имеют прямую текстовую близость "
        f"между сплитами; после добавления связей по `case_group_id` компоненты "
        f"охватывают {n_dev} `dev`- и {n_holdout} `holdout`-кейсов. "
        "Содержимое `holdout` использовано "
        "только для проверки сходства доводов; gold-метки и метрики не смотрели. "
        "Например, десять почти одинаковых доводов с префиксом ID "
        "`202682203297000...` разделены между `dev` и `holdout`. "
        "Часть совпадений отражает шаблон жалобы, поэтому их следует вручную "
        "проверить до окончательного исключения. На текущем разделении "
        "`case_group_id` не гарантирует независимости holdout от dev.", "",
        "**Решение на этом этапе:** не переносить правило в рабочий pipeline и "
        "не использовать текущий holdout для подбора. Вариант BM25 ≤3 — "
        "кандидат с меньшим числом перестановок, но его порог также выбран "
        "после просмотра dev. Перед итоговым тестом нужна независимая выборка "
        "или заранее зафиксированный текстовый фильтр пересечений; для "
        "дальнейшего улучшения стоит проверить отдельный сигнал подходящей "
        "нормы внутри каждой из десяти статей.", "",
        "## Воспроизведение", "",
        "```bash", "./.venv/bin/python scripts/validate_article_top5_selection_dev.py", "```", "",
        f"SHA-256 запросов `{data['input_sha256']['queries']}`; "
        f"ранжирования `{data['input_sha256']['rankings']}`. "
        "Покейсовые изменения и состав пересекающихся компонент сохранены "
        "в `data/analysis/article_top5_validation_dev.json`.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    data = analyze()
    DETAILS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(data), encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


if __name__ == "__main__":
    main()
