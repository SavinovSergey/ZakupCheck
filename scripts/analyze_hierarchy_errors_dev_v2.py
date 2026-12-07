#!/usr/bin/env python3
"""Explain dev v2 retrieval misses from saved, frozen hierarchy traces.

No model runs here. The selected method is the latest combined parent/child
prototype; parent and local child ranks come from its parent_lexical baseline.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.recall import article_key
from index.grounded_retrieval import DENSE_QUERY_PREFIX
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

TRACE = ROOT / "data/analysis/hierarchy_error_analysis_dev_gold_v2.jsonl"
REPORT = ROOT / "evals/reports/hierarchy_error_analysis_dev_gold_v2.md"
ANALYSIS_MODEL = hierarchy.ANALYSIS / "models/bge-m3-russian-legal"


def load_rows() -> tuple[list[dict], dict]:
    queries, cases, _, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    if len(queries) != len(cases):
        raise ValueError("frozen query/case IDs differ")
    hierarchy_state = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(hierarchy_state)
    evidence_state = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (evidence_state["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or evidence_state["meta"]["input_sha256"] != meta["input_sha256"]
            or evidence_state["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("evidence trace does not match frozen dev v2 inputs")
    selected = [row for row in evidence_state["rows"]
                if row["variant"] == "argument_claim" and row["method"] == "combined"]
    parent = {(row["case_id"], row["gold_norm_id"]): row for row in hierarchy_state["rows"]
              if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    flat = {(row["case_id"], row["gold_norm_id"]): row for row in hierarchy_state["rows"]
            if row["variant"] == "argument_claim" and row["method"] == "flat_rrf"}
    gold_by_case = {case["case_id"]: base.resolved_gold_units(case, units) for case in cases}
    primary = {case_id: gold for case_id, gold in gold_by_case.items()
               if base.gold_cohort(gold) == "all_specific"}
    expected = {(case_id, gold.norm_id) for case_id, golds in primary.items() for gold in golds}
    actual = {(row["case_id"], row["gold_norm_id"]) for row in selected}
    if len(primary) != 129 or len(expected) != 164 or len(selected) != 164 or actual != expected:
        raise ValueError("combined trace does not cover the 129/164 primary cohort")
    if set(parent) != expected or set(flat) != expected:
        raise ValueError("baseline traces differ from combined cohort")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ANALYSIS_MODEL, local_files_only=True)
    query_tokens = [len(tokenizer(DENSE_QUERY_PREFIX + row["blind_query"], truncation=False)["input_ids"])
                    for row in queries if row["case_id"] in primary]
    rows = []
    for row in selected:
        case_id, norm_id = row["case_id"], row["gold_norm_id"]
        gold = units[norm_id]
        matching = [chunk.chunk_id for chunk in chunks if base.is_match(gold, chunk, units)]
        own = [chunk.chunk_id for chunk in chunks if norm_id in chunk.norm_ids]
        if not matching:
            reason = "no_m700_representation"
        elif row["article_rank"] > 10:
            reason = "article_outside_top10"
        elif not row["top20_hit"]:
            reason = "evidence_outside_top20"
        elif not row["budget_hit"]:
            reason = "context_budget"
        else:
            reason = "found"
        rank = parent[(case_id, norm_id)]
        full_part = [chunk_id for chunk_id in row["budget_chunk_ids"]
                     if chunk_id.startswith("full_part:")
                     and (norm_id == chunk_id[10:] or norm_id.startswith(chunk_id[10:] + ":"))]
        rows.append({"case_id": case_id, "case_group_id": row["case_group_id"],
                     "gold_norm_id": norm_id, "gold_level": gold.level,
                     "gold_text_excerpt": gold.text[:240], "article": article_key(norm_id),
                     "article_rank": row["article_rank"], "parent_rank": rank["parent_rank"],
                     "local_child_rank": rank["local_child_rank"], "first_loss": reason,
                     "top20_hit": row["top20_hit"], "budget_hit": row["budget_hit"],
                     "flat_budget_hit": flat[(case_id, norm_id)]["budget_hit"],
                     "strict_budget_hit": row["strict_budget_hit"],
                     "coverage_budget": row["coverage_budget"],
                     "matching_m700_chunk_ids": matching, "own_m700_chunk_ids": own,
                     "own_m700_top20": any(chunk_id in row["selected_chunk_ids"] for chunk_id in own),
                     "own_m700_budget": any(chunk_id in row["budget_chunk_ids"] for chunk_id in own),
                     "full_part_budget_ids": full_part,
                     "selected_chunk_ids": row["selected_chunk_ids"],
                     "budget_chunk_ids": row["budget_chunk_ids"]})
    return sorted(rows, key=lambda row: (row["case_id"], row["gold_norm_id"])), {
        "input_sha256": meta["input_sha256"], "audited_cases_sha256": meta["audited_cases_sha256"],
        "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
        "evidence_trace_sha256": base.sha256(evidence.TRACE),
        "dense_query_tokens_max": max(query_tokens),
        "dense_queries_over_512": sum(length > 512 for length in query_tokens),
    }


def rank_pattern(row: dict) -> str:
    if row["first_loss"] != "evidence_outside_top20":
        return row["first_loss"]
    parent, child = row["parent_rank"], row["local_child_rank"]
    if parent is None or child is None:
        raise ValueError("missing rank for an article-top10 gold norm")
    if parent > 20 and child > 3:
        return "parent_and_child_deep"
    if parent > 20:
        return "parent_deep"
    if child > 3:
        return "child_deep"
    return "global_top20_competition"


def norm_label(norm_id: str) -> str:
    tail = norm_id.split(":art.", 1)[1]
    article, *rest = tail.split(":")
    return "ст. " + article + " " + " ".join(part.replace("ch.", "ч. ").replace("p.", "п. ")
                                           for part in rest)


def report(rows: list[dict], meta: dict) -> str:
    if len(rows) != 164:
        raise ValueError("incomplete analysis")
    reason = Counter(row["first_loss"] for row in rows)
    patterns = Counter(rank_pattern(row) for row in rows if row["first_loss"] == "evidence_outside_top20")
    if sum(reason.values()) != 164 or sum(patterns.values()) != reason["evidence_outside_top20"]:
        raise ValueError("error buckets do not partition the primary cohort")
    by_article = defaultdict(list)
    by_norm = defaultdict(list)
    for row in rows:
        by_article[row["article"]].append(row)
        by_norm[row["gold_norm_id"]].append(row)
    lines = ["# Где теряются нормы: статьи, части и m700 чанки · dev gold v2", "",
             "Срез: 129 кейсов / 164 gold-нормы уровня части или пункта, запрос `argument + claim`, "
             "зафиксированные top-10 статей и текущий оценочный вариант `combined` "
             "(иерархия + мост отсылки + одна полная часть). Gold используется только для оценки. "
             "Ранги части и локального чанка взяты из того же запроса в `parent_lexical` и служат "
             "диагностикой; у `combined` порядок может измениться. Числа ниже — частоты меток, "
             "а не независимых правовых норм.", "",
             "## Воронка потерь", "",
             "| Первая наблюдаемая потеря | Меток |",
             "|---|---:|",
             f"| Нет подходящего m700 чанка | {reason['no_m700_representation']} |",
             f"| Gold-статья вне top-10 | {reason['article_outside_top10']} |",
             f"| Evidence вне общего top-20 | {reason['evidence_outside_top20']} |",
             f"| Есть в top-20, но не вошёл в 3000 токенов | {reason['context_budget']} |",
             f"| Найдено в контексте | {reason['found']} |", "",
             f"У всех 129 запросов dense-вход умещается в лимит 512 токенов "
             f"(максимум {meta['dense_query_tokens_max']}, превышений "
             f"{meta['dense_queries_over_512']}); дополнительное усечение токенизатором dense-модели "
             "не объясняет эти потери. Исходный `blind_query` уже был обрезан при подготовке данных.", "",
             "Для 65 потерь в top-20 диагностические ранги базовой иерархии распределились так "
             "(пороговые группы описывают механизм, но не заменяют контрфактический тест):", "",
             "| Ранги parent_lexical | Меток |",
             "|---|---:|",
             f"| Часть глубже 20, локальный чанк не глубже 3 | {patterns['parent_deep']} |",
             f"| Локальный чанк глубже 3, часть не глубже 20 | {patterns['child_deep']} |",
             f"| Оба глубже порогов | {patterns['parent_and_child_deep']} |",
             f"| Оба внутри порогов, но проиграли общий top-20 | {patterns['global_top20_competition']} |", "",
             "## По gold-статьям", "",
             "| Статья | Меток | Групп кейсов | Разных норм | Статья @10 | Flat в бюджете | Combined @20 | Combined в бюджете | Потерь |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for article, subset in sorted(by_article.items(), key=lambda item: (-sum(not row["budget_hit"] for row in item[1]), item[0])):
        lines.append(f"| {article} | {len(subset)} | {len({row['case_group_id'] for row in subset})} | "
                     f"{len({row['gold_norm_id'] for row in subset})} | "
                     f"{sum(row['article_rank'] <= 10 for row in subset)}/{len(subset)} | "
                     f"{sum(row['flat_budget_hit'] for row in subset)}/{len(subset)} | "
                     f"{sum(row['top20_hit'] for row in subset)}/{len(subset)} | "
                     f"{sum(row['budget_hit'] for row in subset)}/{len(subset)} | "
                     f"{sum(not row['budget_hit'] for row in subset)} |")
    lines.extend(["", "## Какие нормы и собственные m700 чанки не проходят", "",
                  "`m700 @20` и `m700 в бюджете` требуют собственный ID нормы в чанке. "
                  "Попадание через полный текст родительской части указано отдельно. "
                  "Для части без собственного m700 чанка показан ноль; её могли представлять дочерние пункты.", "",
                  "| Gold-норма | Меток | Потерь | Статья вне @10 | Собственные m700 ID | Flat в бюджете | m700 @20 | m700 в бюджете | Через полную часть | Combined в бюджете |",
                  "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"])
    for norm_id, subset in sorted(by_norm.items(), key=lambda item: (-sum(not row["budget_hit"] for row in item[1]), -len(item[1]), item[0]))[:15]:
        own = subset[0]["own_m700_chunk_ids"]
        chunk_text = ", ".join(chunk_id.rsplit("_", 1)[-1] for chunk_id in own) if own else "—"
        lines.append(f"| {norm_label(norm_id)} | {len(subset)} | {sum(not row['budget_hit'] for row in subset)} | "
                     f"{sum(row['article_rank'] > 10 for row in subset)} | `{chunk_text}` | "
                     f"{sum(row['flat_budget_hit'] for row in subset)} | "
                     f"{sum(row['own_m700_top20'] for row in subset)} | "
                     f"{sum(row['own_m700_budget'] for row in subset)} | "
                     f"{sum(bool(row['full_part_budget_ids']) for row in subset)} | "
                     f"{sum(row['budget_hit'] for row in subset)} |")
    lines.extend(["", "ID в таблице — суффиксы `chk_2026-08-04_…`; полные ID находятся в покейсовом trace.", "",
                  "## Что показывают частые ошибки", "",
                  "- **Ст. 31, ч. 6:** 11/13 потерь, при этом статья есть в top-10 во всех 13. "
                  "Плоский RRF находил эту норму в 5/13, combined — только в 2/13: "
                  "это три потерянных кейса без новых выигрышей, то есть иерархия здесь ухудшила поиск. "
                  "Для 13 случаев локальный чанк занимает первое место внутри части, но медианный ранг "
                  "самой части — 37. Текст нормы — общий запрет незаконных требований к участникам; "
                  "жалобы описывают конкретные лицензии и СРО. Например, `202600114959013264` "
                  "говорит о лицензируемых противопожарных работах, а часть стоит 45-й. "
                  "Это потеря выбора части при тематическом разрыве между фактом и общей нормой.",
                  "- **Ст. 7, ч. 3:** не найдена 9/9. В пяти случаях статья уже вне top-10; "
                  "в остальных четырёх часть занимает 56-е или 104-е место, хотя её единственный чанк "
                  "первый внутри части. Норма говорит о полноте и достоверности сведений в ЕИС; "
                  "жалобы описывают конкретные противоречия извещения и документации "
                  "(`202600125828001918`). Здесь сочетаются ошибка статьи и семантическая общность нормы.",
                  "- **Ст. 42, ч. 2, п. 1:** 22/32 потери; статья @10 в 31/32. "
                  "Короткий текст пункта лишь отсылает к ст. 33, тогда как жалобы содержат конкретные "
                  "характеристики товара. Медианный локальный ранг — 3; собственный m700 чанк `00708` "
                  "в бюджете лишь 2/32, ещё 8 попаданий обеспечила полная часть. "
                  "Это скрытая отсылка и конкуренция с содержательными нормами ст. 33.",
                  "- **Ст. 42, ч. 2, п. 4:** 7/13 потерь; статья @10 во всех 13. "
                  "Собственный короткий чанк `00711` не попал в top-20 ни разу; "
                  "медианный локальный ранг — 5. Все шесть попаданий в бюджет обеспечило "
                  "расширение до полной части; эти шесть кейсов принадлежат одной группе "
                  "`food_criteria_six_notices`. Повторения не подтверждают переносимость метода.",
                  "- **Ст. 42, ч. 2, п. 3:** 6/8 потерь при статье @10 во всех восьми и "
                  "локальном чанке на месте 1–2. Медианный ранг части — 13, "
                  "поэтому даже хороший локальный чанк часто проигрывает общий top-20.", "",
                  "Выборочно сверены исходные решения для `202600114959013264` и "
                  "`202600125828001918`: ФАС прямо ссылается соответственно на ч. 6 ст. 31 "
                  "и ч. 3 ст. 7 при разборе выбранных доводов. Это подтверждает два примера, "
                  "но не заменяет повторный аудит всех gold-меток.", "",
                  "Все семь потерь после top-20 относятся к ст. 42, ч. 2. В этих кейсах полная часть "
                  "стоит на месте 15–18 и требует 784 диагностических токена; жадная упаковка "
                  "уже потратила большую часть бюджета. В четырёх случаях это одна группа похожих "
                  "извещений. Нужен запасной путь к короткому m700 пункту, когда полная часть не помещается.", "",
                  "## Вывод для следующего опыта", "",
                  "Сначала стоит проверить гибрид с плоской выдачей для **коротких общих частей**, "
                  "которые иерархия опускает (особенно ст. 31 ч. 6), и проверить, как поднять "
                  "ст. 7 ч. 3 по фактическому смыслу жалобы и явным правовым ссылкам. "
                  "Отдельно нужен бюджетный fallback "
                  "от полной ч. 2 ст. 42 к её короткому пункту. Сравнение делать на тех же frozen "
                  "top-10 статьях и dev v2, с парными выигрышами по группам; holdout оставить закрытым.", "",
                  "## Воспроизведение", "", "```bash",
                  ".venv/bin/python scripts/analyze_hierarchy_errors_dev_v2.py",
                  "```", "", "Покейсовая таблица: gitignored `data/analysis/hierarchy_error_analysis_dev_gold_v2.jsonl`. "
                  "SHA-256 зафиксированных входов:", ""])
    for name, digest in meta["input_sha256"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.extend([f"- `audited_cases`: `{meta['audited_cases_sha256']}`",
                  f"- `hierarchy_trace`: `{meta['hierarchy_trace_sha256']}`",
                  f"- `evidence_trace`: `{meta['evidence_trace_sha256']}`", ""])
    return "\n".join(lines)


def main() -> None:
    rows, meta = load_rows()
    TRACE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    REPORT.write_text(report(rows, meta), encoding="utf-8")
    print(f"wrote {REPORT} ({len(rows)} labels)")


if __name__ == "__main__":
    main()
