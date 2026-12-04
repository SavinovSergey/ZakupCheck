#!/usr/bin/env python3
"""Dev-only BM25 query views over complete articles, with frozen dense ranks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import statistics
import sys

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import article_rrf, rank_cards  # noqa: E402
from index.article_condition import article_metrics, source_fusion  # noqa: E402
from index.bm25 import tokenize  # noqa: E402
from schemas.corpus import NormUnit  # noqa: E402
from scripts.eval_article_length_penalty_dev import denominator  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import build_variants  # noqa: E402

CORPUS = ROOT / "data/law/2026-08-04-frozen/norm_units.jsonl"
QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
FROZEN = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
PENALTY = ROOT / "data/analysis/article_length_penalty_dev.json"
DETAILS = ROOT / "data/analysis/article_bm25_query_views_dev.json"
REPORT = ROOT / "evals/reports/article_bm25_query_views_dev.md"
PENALTY_LABEL = "b=1/log/threshold=2/strength=0.5"
VIEWS = ("full", "argument", "claim", "claim_rare16", "claim_rare32", "claim_rare64")
EXTRA = ("full_plus_rare16", "full_plus_rare64")
ARTICLES = ("7", "8", "23", "33", "42")
CUTOFFS = (3, 5, 10)
WORD = re.compile(r"[a-zа-я]{4,}\Z")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def query_view(row: dict, view: str, index: BM25Okapi) -> str:
    argument, separator, claim = row["blind_query"].partition("\nОспариваемое условие:")
    if not separator or not argument.startswith("Довод участника: ") or not claim.strip():
        raise ValueError(f"missing argument/claim boundary: {row['case_id']}")
    if view == "full":
        return row["blind_query"]
    if view == "argument":
        return argument
    claim_query = "Оспариваемое условие:" + claim
    if view == "claim":
        return claim_query
    if not view.startswith("claim_rare"):
        raise ValueError(f"unknown query view: {view}")
    limit = int(view.removeprefix("claim_rare"))
    claim_terms = set(tokenize(claim))
    seen = set()
    terms = []
    for token in tokenize(argument):
        if token in seen or token in claim_terms or token not in index.idf or not WORD.fullmatch(token):
            continue
        seen.add(token)
        terms.append(token)
    # Stable sort retains order of first appearance when IDF ties.
    terms.sort(key=lambda token: -index.idf[token])
    return claim_query + " " + " ".join(terms[:limit])


def reserve_dense_top5(rrf: list[str], dense: list[str]) -> list[str]:
    """Keep the RRF top-5, then admit dense top-5, then fill by RRF."""
    return list(dict.fromkeys([*rrf[:5], *dense[:5], *rrf]))


def measure(rows: list[dict], rankings: dict[str, list[str]]) -> dict:
    result = {}
    for k in CUTOFFS:
        values = [article_metrics(row["gold_articles"], rankings[row["case_id"]], k=k)
                  for row in rows]
        result[str(k)] = {
            "hit": int(sum(value["hit"] for value in values)),
            "recall": statistics.mean(value["recall"] for value in values),
            "ndcg": statistics.mean(value["ndcg"] for value in values),
            "all": sum(value["recall"] == 1 for value in values),
        }
    return result


def main() -> None:
    units = [NormUnit.model_validate_json(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()
             if line]
    cards = build_variants(units)["full_articles"]
    documents = [tokenize(card.text) for card in cards]
    average_length = statistics.mean(len(document) for document in documents)
    divisors = [denominator(len(document), average_length, 2.0, "log", 0.5)
                for document in documents]
    index = BM25Okapi(documents, k1=1.5, b=1.0, epsilon=0.25)
    rows = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in rows if row["split"] == "dev"]
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    penalty = json.loads(PENALTY.read_text(encoding="utf-8"))
    cases = frozen["cases"]
    if len(rows) != 139 or len(cases) != 139 or {row["case_id"] for row in rows} != set(cases):
        raise ValueError("frozen dev case IDs differ")
    if (not frozen["corpus_sha256"] == penalty["corpus_sha256"] == sha256(CORPUS) or
            not frozen["queries_sha256"] == penalty["queries_sha256"] == sha256(QUERIES)):
        raise ValueError("input fingerprints differ")
    previous_top10 = penalty["selected_top10_rankings"][PENALTY_LABEL]
    if set(previous_top10) != set(cases):
        raise ValueError("previous penalty case IDs differ")

    bm25 = {view: {} for view in VIEWS}
    query_lengths = {view: [] for view in VIEWS}
    rankings = {}
    for row in rows:
        case_id = row["case_id"]
        case = cases[case_id]
        if case["gold_articles"] != row["gold_articles"] or len(case["dense"]) != 84:
            raise ValueError(f"frozen case differs: {case_id}")
        rankings[case_id] = {"current": case["fused"]["current"]}
        for view in VIEWS:
            tokens = tokenize(query_view(row, view, index))
            query_lengths[view].append(len(tokens))
            scores = index.get_scores(tokens)
            bm25[view][case_id] = rank_cards(cards, [float(score) / divisor
                                                      for score, divisor in zip(scores, divisors, strict=True)])
            rankings[case_id][view + "_bm25"] = bm25[view][case_id]
            fused = source_fusion(case["dense"], bm25[view][case_id])
            rankings[case_id][view + "_rrf"] = fused
            rankings[case_id][view + "_reserve"] = reserve_dense_top5(fused, case["dense"])
        if rankings[case_id]["full_rrf"][:10] != previous_top10[case_id]:
            raise ValueError(f"full-query baseline does not replay: {case_id}")
        for suffix, view in (("full_plus_rare16", "claim_rare16"),
                             ("full_plus_rare64", "claim_rare64")):
            lexical = article_rrf([bm25["full"][case_id], bm25[view][case_id]],
                                  weights=[2, 1], k=30, limit=84)
            fused = source_fusion(case["dense"], lexical)
            rankings[case_id][suffix + "_rrf"] = fused
            rankings[case_id][suffix + "_reserve"] = reserve_dense_top5(fused, case["dense"])
        if any(len(ranking) != 84 or len(set(ranking)) != 84 for ranking in rankings[case_id].values()):
            raise ValueError(f"incomplete ranking: {case_id}")

    methods = ("current", *(view + suffix for view in VIEWS for suffix in ("_bm25", "_rrf", "_reserve")),
               *(view + suffix for view in EXTRA for suffix in ("_rrf", "_reserve")))
    output = {
        "split": "dev", "cases": len(rows), "corpus_sha256": sha256(CORPUS),
        "queries_sha256": sha256(QUERIES), "frozen_sha256": sha256(FROZEN),
        "penalty_sha256": sha256(PENALTY), "penalty_label": PENALTY_LABEL,
        "median_query_tokens": {view: statistics.median(values) for view, values in query_lengths.items()},
        "metrics": {method: measure(rows, {case_id: rank[method] for case_id, rank in rankings.items()})
                    for method in methods},
        "gold_article_top10": {
            method: {
                article: sum(f"art.{article}" in rankings[row["case_id"]][method][:10]
                             for row in rows if article in row["gold_articles"])
                for article in ARTICLES
            } for method in methods
        },
        "rankings": rankings,
    }
    DETAILS.parent.mkdir(parents=True, exist_ok=True)
    DETAILS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.write_text(report(output), encoding="utf-8")
    print(f"wrote {DETAILS}\nwrote {REPORT}")


def report(data: dict) -> str:
    selected = (
        ("current", "Текущий RRF с прежним BM25"),
        ("full_bm25", "Новый BM25: полный запрос"),
        ("full_rrf", "Новый RRF: полный запрос"),
        ("full_reserve", "Новый RRF + dense top-5: полный запрос"),
        ("argument_rrf", "Новый RRF: только довод"),
        ("claim_rrf", "Новый RRF: только claim"),
        ("claim_rare16_rrf", "Новый RRF: claim + 16 редких терминов"),
        ("claim_rare64_rrf", "Новый RRF: claim + 64 редких термина"),
        ("full_plus_rare16_rrf", "RRF: полный + короткий BM25 (2:1), затем dense"),
        ("full_plus_rare64_rrf", "RRF: полный + длиннее короткий BM25 (2:1), затем dense"),
        ("full_plus_rare64_reserve", "То же + dense top-5"),
    )
    lines = [
        "# Короткий запрос для BM25 по полным статьям · dev", "",
        "139 `dev/blind`-кейсов. Индекс содержит те же 84 полных исходных текста статей. BM25: `k1=1.5`, `b=1`, `epsilon=0.25`, логарифмический штраф `score = BM25 / (1 + 0.5 ln(max(1, L/(2 × L̄))))`. Dense-рейтинг для полного `blind_query` зафиксирован; в RRF `k=30`. `holdout` и рабочий pipeline не затрагивались.", "",
        f"Корпус SHA-256 `{data['corpus_sha256']}`; запросы `{data['queries_sha256']}`; dense/full baseline `{data['frozen_sha256']}`; эксперимент штрафа `{data['penalty_sha256']}`. Новый RRF с полным запросом воспроизведён для каждого из 139 ID.", "",
        "## Виды BM25-запроса", "",
        "`full` — весь `blind_query`; `argument` — полный довод до разделителя claim; `claim` — только оспариваемое условие. `claim_rareN` — claim плюс N уникальных токенов довода с максимальным IDF в том же индексе; цифры, слова короче четырёх букв и слова вне корпуса исключены. Gold-разметка не используется при выборе токенов. Повторы с claim удалены. Формулировки довода и claim взяты из одного и того же проверенного запроса.", "",
        "| Вид | Медиана BM25-токенов запроса |",
        "|---|---:|",
    ]
    for view in VIEWS:
        lines.append(f"| `{view}` | {data['median_query_tokens'][view]:g} |")
    lines += ["", "В `reserve` первые пять статей остаются из RRF; затем добавляются отсутствующие статьи dense top-5, свободные места заполняются по RRF. В `full_plus_rare` два BM25-ранга объединяются с весами `2:1`, затем смешиваются с dense `1:1`.", "",
              "## Результаты", "",
              "`Hit` и `All` — число кейсов из 139; `Recall` — средняя доля найденных gold-статей на кейс.", "",
              "| Метод | Hit@5 | Recall@5 | Hit@10 | Recall@10 | All@10 | ст. 7 @10 | ст. 8 @10 | ст. 23 @10 | ст. 42 @10 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, name in selected:
        m = data["metrics"][method]
        g = data["gold_article_top10"][method]
        lines.append(f"| {name} | {m['5']['hit']}/139 | {m['5']['recall']:.3f} | "
                     f"{m['10']['hit']}/139 | {m['10']['recall']:.3f} | "
                     f"{m['10']['all']}/139 | {g['7']}/12 | {g['8']}/6 | {g['23']}/4 | {g['42']}/91 |")
    lines += ["", "## Вывод", "",
              "Короткий запрос нельзя использовать как прямую замену полного для BM25: claim сам по себе резко снижает Recall@5 и Recall@10. Детерминированный отбор редких терминов улучшает claim-only, но даже 64 термина не догоняют полный запрос. Полный довод без claim близок к полному запросу, но не восстанавливает статьи 8 и 23.", "",
              "Дополнительный короткий BM25-сигнал внутри RRF тоже не доминирует полный запрос: отдельные случаи статьи 8 или 23 поднимаются, но качество top-5 падает. Резервирование dense top-5 эффективно для статьи 7 и top-10, но не решает 8 и 23. Это исследование на том же `dev`, поэтому по нему не следует выбирать окончательный метод. Полные ранги, все виды запросов, результаты top-3/5/10 и показатели статей 33/42 сохранены в `data/analysis/article_bm25_query_views_dev.json`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
