#!/usr/bin/env python3
"""Dev-only exact RRF check: frozen dense with source-text BM25 alternatives."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.article_cards import card_chunks, rank_cards  # noqa: E402
from index.article_condition import article_metrics, representation_fusion, source_fusion  # noqa: E402
from index.bm25 import Bm25Index, tokenize  # noqa: E402
from index.dense import SentenceTransformerEncoder, normalize  # noqa: E402
from index.error_analysis import paired_group_bootstrap  # noqa: E402
from index.grounded_retrieval import DENSE_QUERY_PREFIX  # noqa: E402
from scripts.eval_article_verbatim_bm25_dev import (  # noqa: E402
    BASELINE, DETAILS as BM25_DETAILS, EDITION, QUERIES,
)
from scripts.run_frozen_article_rrf import (  # noqa: E402
    LOCAL_DENSE_MODEL, QUERY_MAX_TOKENS, build_representations,
    dense_query_windows, load_queries,
)

PROGRESS = ROOT / "data/analysis/article_verbatim_fusion_dev.progress.json"
DETAILS = ROOT / "data/analysis/article_verbatim_fusion_dev.json"
REPORT = ROOT / "evals/reports/article_verbatim_fusion_dev.md"
METHODS = ("current", "full_articles", "full_except_42_sections")
CUTOFFS = (3, 5, 10)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def aggregate(rows: list[dict], cases: dict[str, dict]) -> dict:
    output = {"metrics": {}, "changes": {}, "article_hits": {}, "intervals": {}}
    groups = [row["case_group_id"] for row in rows]
    for method in METHODS:
        output["metrics"][method] = {}
        for k in CUTOFFS:
            vals = [article_metrics(row["gold_articles"], cases[row["case_id"]]["fused"][method], k=k)
                    for row in rows]
            output["metrics"][method][str(k)] = {
                "hit": int(sum(v["hit"] for v in vals)),
                "recall": statistics.mean(v["recall"] for v in vals),
                "ndcg": statistics.mean(v["ndcg"] for v in vals),
                "all": sum(v["recall"] == 1 for v in vals),
            }
        output["article_hits"][method] = {}
        for article in ("7", "8", "23", "31", "33", "42"):
            gold_rows = [row for row in rows if article in row["gold_articles"]]
            output["article_hits"][method][article] = {
                "gold_n": len(gold_rows),
                "gold_top5": sum(f"art.{article}" in cases[row["case_id"]]["fused"][method][:5]
                                 for row in gold_rows),
                "non_gold_top5": sum(f"art.{article}" in cases[row["case_id"]]["fused"][method][:5]
                                     for row in rows if article not in row["gold_articles"]),
            }
    for method in METHODS[1:]:
        output["changes"][method] = {}
        output["intervals"][method] = {}
        for k in CUTOFFS:
            gained, lost = Counter(), Counter()
            added_cases, lost_cases = [], []
            old_hit, new_hit, old_recall, new_recall = [], [], [], []
            for row in rows:
                gold = {f"art.{article}" for article in row["gold_articles"]}
                old = set(cases[row["case_id"]]["fused"]["current"][:k]) & gold
                new = set(cases[row["case_id"]]["fused"][method][:k]) & gold
                gained.update(new - old)
                lost.update(old - new)
                if new and not old:
                    added_cases.append(row["case_id"])
                elif old and not new:
                    lost_cases.append(row["case_id"])
                old_hit.append(float(bool(old)))
                new_hit.append(float(bool(new)))
                old_recall.append(len(old) / len(gold))
                new_recall.append(len(new) / len(gold))
            output["changes"][method][str(k)] = {
                "gold_gained": dict(sorted(gained.items())),
                "gold_lost": dict(sorted(lost.items())),
                "case_hit_gained": added_cases,
                "case_hit_lost": lost_cases,
            }
            for metric, before, after in (("hit", old_hit, new_hit),
                                          ("recall", old_recall, new_recall)):
                ci = paired_group_bootstrap(before, after, groups, samples=5000, seed=20261008)
                output["intervals"][method][f"{metric}@{k}"] = [ci.mean_delta, ci.low, ci.high]
    return output


def markdown(data: dict) -> str:
    s = data["summary"]
    labels = {"current": "Текущий RRF",
              "full_articles": "RRF + BM25 по полным статьям",
              "full_except_42_sections": "RRF + BM25 с секциями ст. 42"}
    lines = [
        "# Итоговый RRF с BM25 по полным статьям · dev", "",
        "Точный контроль на 139 `dev/blind`-кейсах: прежний dense-рейтинг всех 84 статей и тот же RRF (`k=30`, веса `1:1`), меняется только BM25-ветвь. Сравниваются текущая ветвь, полные исходные тексты всех статей и полные тексты остальных статей с прежними 33 секционными карточками статьи 42. Каждая восстановленная выдача dense и baseline RRF сверена покейсово с зафиксированным результатом. `holdout` не использовался.", "",
        f"Корпус SHA-256 `{data['corpus_sha256']}`; запросы `{data['queries_sha256']}`; baseline `{data['baseline_sha256']}`; BM25-абляция `{data['bm25_details_sha256']}`; dense cards `{data['dense_cards_sha256']}`. Dense-модель `{data['model']}`, окно запросов 8192 токенов, окно карточек 512 токенов.", "",
        "| Итоговый метод | Hit@3 | Recall@3 | NDCG@3 | Hit@5 | Recall@5 | NDCG@5 | All@5 | Hit@10 | Recall@10 | All@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        a, b, c = (s["metrics"][method][str(k)] for k in CUTOFFS)
        lines.append(f"| {labels[method]} | {a['hit']}/139 | {a['recall']:.3f} | {a['ndcg']:.3f} | "
                     f"{b['hit']}/139 | {b['recall']:.3f} | {b['ndcg']:.3f} | {b['all']}/139 | "
                     f"{c['hit']}/139 | {c['recall']:.3f} | {c['all']}/139 |")
    lines += ["", "## Парные изменения относительно текущего RRF", "",
              "| Замена BM25 | Порог | Добавлено / потеряно gold-статей | Кейсов с новым / потерянным Hit | ΔRecall, 95% CI по группам |",
              "|---|---:|---:|---:|---:|"]
    for method in METHODS[1:]:
        for k in CUTOFFS:
            changes = s["changes"][method][str(k)]
            mean, low, high = s["intervals"][method][f"recall@{k}"]
            lines.append(f"| {labels[method]} | @{k} | "
                         f"+{sum(changes['gold_gained'].values())} / −{sum(changes['gold_lost'].values())} | "
                         f"{len(changes['case_hit_gained'])} / {len(changes['case_hit_lost'])} | "
                         f"{mean:+.3f} [{low:+.3f}; {high:+.3f}] |")
    lines += ["", "## Отдельные статьи", "",
              "Попадания статьи в итоговый top-5 при наличии / отсутствии её в gold. Отсутствие gold-метки не доказывает нерелевантность статьи.", "",
              "| Статья | Gold-кейсов | Текущий | Все статьи целиком | Секции 42 |",
              "|---|---:|---:|---:|---:|"]
    for article in ("7", "8", "23", "31", "33", "42"):
        records = [s["article_hits"][method][article] for method in METHODS]
        lines.append(f"| {article} | {records[0]['gold_n']} | " + " | ".join(
            f"{record['gold_top5']} / {record['non_gold_top5']}" for record in records) + " |")
    lines += ["", "## Вывод", "",
              f"Замена BM25 на полные тексты улучшает `Hit@5` на {s['metrics']['full_articles']['5']['hit'] - s['metrics']['current']['5']['hit']} кейса, но снижает `Hit@10` на {s['metrics']['current']['10']['hit'] - s['metrics']['full_articles']['10']['hit']} и `Recall@10` на {s['metrics']['current']['10']['recall'] - s['metrics']['full_articles']['10']['recall']:.3f}. У top-10 добавлены {sum(s['changes']['full_articles']['10']['gold_gained'].values())} gold-статьи и потеряны {sum(s['changes']['full_articles']['10']['gold_lost'].values())}; потеряны главным образом статьи 7 и 23 (по четыре), тогда как статья 33 выиграла. Поэтому полная замена BM25-ветви пока не подходит, если важна полнота top-10. При прямом смешивании длинных статей с секциями статьи 42 итоговый RRF тоже резко ухудшается.", "",
              "Это исследовательское сравнение на том же `dev`, где уже подбирались представления и запросы. Интервалы парные по `case_group_id` (5000 повторов, seed 20261008) и не являются независимой проверкой. Полные покейсовые рейтинги и переходы сохранены локально в `data/analysis/article_verbatim_fusion_dev.json`. Рабочий pipeline не менялся, коммит не создавался.", ""]
    return "\n".join(lines)


def main() -> None:
    rows = load_queries(QUERIES, None, split="dev")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    bm25 = json.loads(BM25_DETAILS.read_text(encoding="utf-8"))
    if baseline["split"] != "dev" or baseline["partial"] or len(baseline["cases"]) != 139:
        raise ValueError("expected complete dev baseline")
    if bm25["split"] != "dev" or bm25["cases"] != 139:
        raise ValueError("expected complete dev BM25 experiment")
    if (baseline["queries_sha256"] != sha256(QUERIES) or
            bm25["queries_sha256"] != sha256(QUERIES) or
            baseline["corpus_sha256"] != sha256(EDITION) or
            bm25["corpus_sha256"] != sha256(EDITION)):
        raise ValueError("input fingerprints differ")
    baseline_by_id = {case["case_id"]: case for case in baseline["cases"]}
    expected_ids = {row["case_id"] for row in rows}
    if set(baseline_by_id) != expected_ids or set(bm25["rankings"]) != expected_ids:
        raise ValueError("case IDs differ")
    identity = {"corpus_sha256": sha256(EDITION), "queries_sha256": sha256(QUERIES),
                "baseline_sha256": sha256(BASELINE), "bm25_details_sha256": sha256(BM25_DETAILS),
                "dense_cards_sha256": baseline["cards_sha256"],
                "model": str(LOCAL_DENSE_MODEL)}
    if PROGRESS.exists():
        progress = json.loads(PROGRESS.read_text(encoding="utf-8"))
        if progress["identity"] != identity:
            raise ValueError("progress belongs to different inputs")
    else:
        progress = {"identity": identity, "cases": {}}
    if len(progress["cases"]) < len(rows):
        structural, lexical, dense = build_representations(EDITION.parent, ROOT / "data/analysis/article_summaries_deepseek.jsonl")
        encoder = SentenceTransformerEncoder(str(LOCAL_DENSE_MODEL), query_prefix=DENSE_QUERY_PREFIX,
                                             document_prefix="", max_tokens=512)
        vectors = normalize(encoder.encode([card.text for card in dense], prefix=""))
        encoder.model.max_seq_length = QUERY_MAX_TOKENS
        encoder.max_tokens = QUERY_MAX_TOKENS
        tokenizer = encoder.model.tokenizer
        structural_index = Bm25Index(card_chunks(structural, "2026-08-04"))
        lexical_index = Bm25Index(card_chunks(lexical, "2026-08-04"))
        for i, row in enumerate(rows, 1):
            case_id = row["case_id"]
            if case_id in progress["cases"]:
                continue
            query = row["blind_query"]
            windows = dense_query_windows(query, tokenizer)
            query_vectors = normalize(encoder.encode(windows, prefix=DENSE_QUERY_PREFIX))
            dense_rank = rank_cards(dense, (vectors @ query_vectors.T).max(axis=1))
            tokens = tokenize(query)
            old_bm25 = representation_fusion(
                rank_cards(structural, structural_index._bm25.get_scores(tokens)),
                rank_cards(lexical, lexical_index._bm25.get_scores(tokens)),
            )
            old_fused = source_fusion(dense_rank, old_bm25)
            expected = baseline_by_id[case_id]["rankings"]["blind"]
            if (dense_rank[:10] != expected["summary.dense"] or
                    old_bm25[:10] != expected["bm25"] or
                    old_fused[:10] != expected["rrf_summary_dense_bm25"]):
                raise ValueError(f"frozen baseline mismatch: {case_id}")
            new_bm25 = {method: bm25["rankings"][case_id][method] for method in METHODS[1:]}
            if any(len(ranking) != 84 or len(set(ranking)) != 84 for ranking in new_bm25.values()):
                raise ValueError(f"incomplete new BM25 ranking: {case_id}")
            progress["cases"][case_id] = {
                "gold_articles": row["gold_articles"],
                "case_group_id": row["case_group_id"],
                "dense": dense_rank,
                "bm25": {"current": old_bm25, **new_bm25},
                "fused": {"current": old_fused, **{
                    method: source_fusion(dense_rank, ranking) for method, ranking in new_bm25.items()}},
            }
            save(PROGRESS, progress)
            print(f"verified {i}/{len(rows)}", flush=True)
    cases = progress["cases"]
    if set(cases) != {row["case_id"] for row in rows}:
        raise ValueError("missing cases")
    for row in rows:
        case = cases[row["case_id"]]
        if case["gold_articles"] != row["gold_articles"] or case["case_group_id"] != row["case_group_id"]:
            raise ValueError("progress gold/group mismatch")
        if case["fused"]["current"][:10] != baseline_by_id[row["case_id"]]["rankings"]["blind"]["rrf_summary_dense_bm25"]:
            raise ValueError("progress baseline ranking mismatch")
    data = {**identity, "split": "dev", "cases": cases, "summary": aggregate(rows, cases)}
    save(DETAILS, data)
    REPORT.write_text(markdown(data), encoding="utf-8")
    print(markdown(data).split("## Парные изменения")[0], flush=True)


if __name__ == "__main__":
    main()
