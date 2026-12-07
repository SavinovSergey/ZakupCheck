#!/usr/bin/env python3
"""Generalize search-only prefixes to every short explicit point reference.

This is a dev-only, fixed-class ablation. Gold selects evaluation rows only.
The article shortlist, parent representation, source evidence and context budget
are identical to parent_child_evidence_dev_gold_v2.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from index.bm25 import Bm25Index, tokenize
from index.chunking_roles import covered_fraction
from index.dense import DenseIndex, SentenceTransformerEncoder, corpus_fingerprint, normalize
from index.error_analysis import paired_group_bootstrap
from index.grounded_retrieval import DENSE_MODEL, DENSE_QUERY_PREFIX
from index.recall import article_key
from scripts import eval_exact_norm_funnel as base
from scripts import eval_exact_norm_funnel_dev_v2 as v2
from scripts import eval_parent_child_evidence_dev_v2 as evidence
from scripts import eval_parent_child_hierarchy_dev_v2 as hierarchy

TRACE = hierarchy.ANALYSIS / "short_reference_prefix_dev_gold_v2.json"
REPORT = ROOT / "evals/reports/short_reference_prefix_dev_gold_v2.md"
TARGET = "44FZ:2026-08-04:art.42:ch.2:p.1"
VARIANTS = ("baseline", "heading_reference", "heading_reference_rule")
MAX_POINT_CHARS = 240  # same formal class as the frozen reference bridge
MAX_RULE_CHARS = 350


def first_rule(text: str) -> str:
    """Use a source verbatim first sentence, bounded before embedding."""
    enumeration = re.match(r"^\d+(?:\.\d+)?[.)]\s*", text)
    start = enumeration.end() if enumeration else 0
    body = text[start:]
    terminators = [body.find(mark) for mark in (". ", "; (") if mark in body]
    cut = min(terminators) if terminators else len(body)
    sentence = text[:start + cut]
    if cut < len(body):
        sentence += "." if body[cut:cut + 2] == ". " else ";"
    if len(sentence) <= MAX_RULE_CHARS:
        return sentence
    return sentence[:MAX_RULE_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def reference_prefixes(chunks: list, units: dict) -> tuple[dict[int, dict[str, str]], dict[int, str]]:
    """Choose all eligible children and their first substantive referenced rule.

    No case text or gold is read. A referenced article without points falls back
    to its first part. Repealed units are skipped using source text and metadata.
    """
    by_article = defaultdict(list)
    for unit in units.values():
        by_article[unit.article].append(unit)
    result: dict[int, dict[str, str]] = {}
    source_ids: dict[int, str] = {}
    for index, chunk in enumerate(chunks):
        unit = units[chunk.norm_ids[0]]
        if unit.level != "point" or len(unit.text) > MAX_POINT_CHARS:
            continue
        match = hierarchy.REF_PATTERN.search(unit.text)
        if match is None:
            continue
        referenced_id = unit.norm_id.split(":art.", 1)[0] + ":art." + match.group(1)
        if referenced_id not in units:
            continue
        referenced = units[referenced_id]
        own_article = units[unit.norm_id.split(":ch.", 1)[0]]
        parent = units[unit.parent_norm_id]
        if parent.level != "part":
            raise ValueError(f"short point has no source part: {unit.norm_id}")
        heading = f"Статья {unit.article}. {own_article.title}\n{parent.text.split(chr(10), 1)[0]}\n"
        reference = f"Статья {referenced.article}. {referenced.title}\n"
        candidates = sorted((source for source in by_article[referenced.article]
                             if source.level in ("point", "part") and not source.is_repealed
                             and "утратил силу" not in source.text[:100].lower()),
                            key=lambda source: (source.level != "point", source.order))
        if not candidates:
            raise ValueError(f"no substantive referenced unit: {referenced_id}")
        source = candidates[0]
        source_ids[index] = source.norm_id
        result[index] = {
            "heading_reference": heading + reference,
            "heading_reference_rule": heading + reference + first_rule(source.text) + "\n",
        }
    return result, source_ids


def evaluate() -> dict:
    queries, cases, article_trace, chunks, units, meta = v2.load_audited(hierarchy.input_args())
    cases_by_id = {case["case_id"]: case for case in cases}
    primary = {case_id: gold for case_id, case in cases_by_id.items()
               if base.gold_cohort(gold := base.resolved_gold_units(case, units)) == "all_specific"}
    if len(primary) != 129 or sum(map(len, primary.values())) != 164:
        raise ValueError("audited dev v2 cohort changed")
    prefix_map, source_ids = reference_prefixes(chunks, units)
    if len(prefix_map) != 7 or len({chunks[i].norm_ids[0] for i in prefix_map}) != 7:
        raise ValueError("frozen eligible short-reference class changed")
    target_indices = [i for i in prefix_map if TARGET in chunks[i].norm_ids]
    if len(target_indices) != 1:
        raise ValueError("target point must appear in eligible class once")
    target_index = target_indices[0]
    parent_chunks, chunk_parents, parent_index, children = hierarchy.parent_units(chunks, units)
    encoder = SentenceTransformerEncoder(str(hierarchy.ANALYSIS / "models/bge-m3-russian-legal"),
                                         query_prefix=DENSE_QUERY_PREFIX, document_prefix="", max_tokens=512)
    dense = DenseIndex.load_cached(chunks, encoder, cache_dir=hierarchy.ANALYSIS / "dense_exact_norm_m700",
                                   model_name=DENSE_MODEL, max_chunk=700)
    if dense is None:
        raise FileNotFoundError("frozen m700 dense cache missing")
    changed_indices = sorted(prefix_map)
    replacement_vectors: dict[str, np.ndarray] = {}
    for variant in VARIANTS[1:]:
        texts = [prefix_map[i][variant] + chunks[i].text for i in changed_indices]
        replacement_vectors[variant] = normalize(encoder.encode(texts, prefix=""))
    parent_bm25 = BM25Okapi([tokenize(chunk.text) or ["_empty"] for chunk in parent_chunks])
    baseline_local = {key: Bm25Index([chunks[i] for i in indices]) for key, indices in children.items()}
    local_indexes = {"baseline": baseline_local}
    touched_parents = {chunk_parents[i] for i in changed_indices}
    for variant in VARIANTS[1:]:
        local_indexes[variant] = dict(baseline_local)
        for parent in touched_parents:
            local_indexes[variant][parent] = Bm25Index([
                chunks[i].model_copy(update={"text": prefix_map[i][variant] + chunks[i].text})
                if i in prefix_map else chunks[i] for i in children[parent]
            ])
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        by_article[article_key(chunk.norm_ids[0])].append(i)
    query_items = [(row["case_id"], base.paired_queries(row["blind_query"])["argument_claim"])
                   for row in queries if row["case_id"] in primary]
    vectors = normalize(encoder.encode([query for _, query in query_items], prefix=DENSE_QUERY_PREFIX))
    previous_hierarchy = json.loads(hierarchy.TRACE.read_text(encoding="utf-8"))
    hierarchy.verify_saved_state(previous_hierarchy)
    previous_evidence = json.loads(evidence.TRACE.read_text(encoding="utf-8"))
    if (previous_evidence["meta"]["hierarchy_trace_sha256"] != base.sha256(hierarchy.TRACE)
            or previous_evidence["meta"]["audited_cases_sha256"] != meta["audited_cases_sha256"]):
        raise ValueError("evidence trace does not match frozen inputs")
    direct_reference = {row["case_id"]: row for row in previous_hierarchy["rows"]
                        if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    combined_reference = {row["case_id"]: row for row in previous_evidence["rows"]
                          if row["variant"] == "argument_claim" and row["method"] == "combined"}
    direct_gold_reference = {(row["case_id"], row["gold_norm_id"]): row
                             for row in previous_hierarchy["rows"]
                             if row["variant"] == "argument_claim" and row["method"] == "parent_lexical"}
    combined_gold_reference = {(row["case_id"], row["gold_norm_id"]): row
                               for row in previous_evidence["rows"]
                               if row["variant"] == "argument_claim" and row["method"] == "combined"}
    rows = []
    checks = 0
    for (case_id, query), vector in zip(query_items, vectors, strict=True):
        article_order = article_trace["rankings"][case_id + ":blind"][base.STAGE][base.ARTICLE_METHOD]
        candidates = sorted(i for article in article_order[:10] for i in by_article.get(article, []))
        candidate_parents = {chunk_parents[i] for i in candidates}
        parent_lexical = parent_bm25.get_scores(tokenize(query))
        original_dense_scores = dense._vectors @ vector
        for variant in VARIANTS:
            dense_scores = original_dense_scores.copy()
            if variant != "baseline":
                dense_scores[changed_indices] = replacement_vectors[variant] @ vector
            max_child = np.array([max(float(dense_scores[i]) for i in children[key])
                                  for key in parent_index], dtype=np.float32)
            parent_order = hierarchy.rank_parents(candidate_parents, parent_index, parent_lexical,
                                                  np.zeros(len(parent_index)), max_child)["parent_lexical"]
            child_orders = hierarchy.local_child_orders(
                query, dense_scores, {key: children[key] for key in candidate_parents}, local_indexes[variant])
            target_local_rank = (child_orders[chunk_parents[target_index]].index(target_index) + 1
                                 if target_index in candidates else None)
            direct = hierarchy.traverse_children(parent_order, child_orders)
            bridged = evidence.reference_bridge(direct, parent_order, child_orders,
                                                chunks, units, article_order)
            rankings = {
                "direct": [chunks[i] for i in direct],
                "combined": evidence.expand_one_part(bridged, chunks, chunk_parents, units),
            }
            for stage, ranked in rankings.items():
                selected = ranked[:base.MAX_CHUNKS]
                packed = base.budget_pack(ranked)
                selected_ids = [chunk.chunk_id for chunk in selected]
                packed_ids = [chunk.chunk_id for chunk in packed]
                if variant == "baseline":
                    reference = (direct_reference if stage == "direct" else combined_reference)[case_id]
                    if (selected_ids != reference["selected_chunk_ids"]
                            or packed_ids != reference["budget_chunk_ids"]):
                        raise ValueError(f"baseline changed: {case_id}/{stage}")
                    checks += 1
                for gold in primary[case_id]:
                    row = {
                        "case_id": case_id, "case_group_id": cases_by_id[case_id]["case_group_id"],
                        "gold_norm_id": gold.norm_id, "gold_level": gold.level,
                        "variant": variant, "stage": stage,
                        "article_rank": article_order.index(article_key(gold.norm_id)) + 1,
                        "target_local_rank": target_local_rank,
                        "target_parent_rank": (parent_order.index(chunk_parents[target_index]) + 1
                                               if target_index in candidates else None),
                        "target_direct_rank": (direct.index(target_index) + 1 if target_index in candidates else None),
                        "target_bridged_rank": (bridged.index(target_index) + 1 if target_index in candidates else None),
                        "top20_hit": any(base.is_match(gold, chunk, units) for chunk in selected),
                        "budget_hit": any(base.is_match(gold, chunk, units) for chunk in packed),
                        "strict_budget_hit": any(gold.norm_id in chunk.norm_ids for chunk in packed),
                        "coverage_budget": covered_fraction(packed, (gold.char_start, gold.char_end)),
                        "selected_chunk_ids": selected_ids, "budget_chunk_ids": packed_ids,
                    }
                    if variant == "baseline":
                        reference = (direct_gold_reference if stage == "direct" else combined_gold_reference)[
                            (case_id, gold.norm_id)]
                        if (row["strict_budget_hit"] != reference["strict_budget_hit"]
                                or row["coverage_budget"] != reference["coverage_budget"]):
                            raise ValueError(f"baseline evidence changed: {case_id}/{stage}/{gold.norm_id}")
                    rows.append(row)
    if checks != 258 or len(rows) != 164 * len(VARIANTS) * 2:
        raise ValueError("incomplete short-reference experiment")
    return {
        "meta": {
            "split": "dev", "gold_version": "claim_specific_dev_v2", "query_variant": "argument_claim",
            "eligible_rule": "point <=240 chars and first explicit 'в соответствии со статьей N'",
            "eligible_count": len(prefix_map),
            "eligible": [{"chunk_id": chunks[i].chunk_id, "norm_id": chunks[i].norm_ids[0],
                          "reference_source_id": source_ids[i], "prefixes": prefix_map[i]}
                         for i in changed_indices],
            "prefix_sha256": {variant: hashlib.sha256("\0".join(prefix_map[i][variant]
                             for i in changed_indices).encode()).hexdigest() for variant in VARIANTS[1:]},
            "target_norm_id": TARGET, "target_chunk_id": chunks[target_index].chunk_id,
            "input_sha256": meta["input_sha256"], "audited_cases_sha256": meta["audited_cases_sha256"],
            "article_ranking_sha256": base.sha256(hierarchy.input_args().article_ranking),
            "child_corpus_fingerprint": corpus_fingerprint(chunks),
            "hierarchy_trace_sha256": base.sha256(hierarchy.TRACE),
            "evidence_trace_sha256": base.sha256(evidence.TRACE),
            "model": DENSE_MODEL, "query_prefix": DENSE_QUERY_PREFIX, "document_prefix": "",
            "baseline_case_checks": checks,
            "budget_max_chunks": base.MAX_CHUNKS, "budget_tokens": base.TOKEN_BUDGET,
        }, "rows": rows,
    }


def render(state: dict) -> str:
    rows = state["rows"]
    lookup = {(row["case_id"], row["gold_norm_id"], row["stage"], row["variant"]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate rows")
    case_ids = sorted({row["case_id"] for row in rows})
    target_cases = sorted({row["case_id"] for row in rows if row["gold_norm_id"] == TARGET})
    target_groups = {row["case_group_id"] for row in rows if row["gold_norm_id"] == TARGET}
    eligible_norms = {row["norm_id"] for row in state["meta"]["eligible"]}
    labeled_eligible = Counter(row["gold_norm_id"] for row in rows if row["variant"] == "baseline"
                               and row["stage"] == "combined" and row["gold_norm_id"] in eligible_norms)
    lines = ["# Поисковая приставка ко всем коротким отсылочным пунктам · dev gold v2", "",
             "Формальный класс зафиксирован до оценки: m700 чанк пункта, текст нормы не длиннее "
             "240 символов и явная конструкция «в соответствии со статьёй N». Отсылка ищется в "
             "самой норме; номер статьи, заголовки, вводная фраза родительской части и первое "
             "содержательное правило упомянутой статьи берутся только из зафиксированного корпуса. "
             "Если в статье нет пунктов, используется первая часть. Утратившие силу нормы пропускаются. "
             "Приставки изменяют только BM25 и dense представление дочернего чанка. Цитата, её ID, "
             "стоимость в бюджете, текст родительской части и порядок статей неизменны. "
             "Gold используется только для оценки; holdout и рабочий pipeline не затронуты.", "",
             f"Класс содержит {len(eligible_norms)} разных норм / {state['meta']['eligible_count']} чанков. "
             f"Среди 164 gold-указаний 129 кейсов на эти нормы приходится {sum(labeled_eligible.values())} "
             f"указания, все — к `{TARGET}` ({len(target_cases)} кейса / "
             f"{len(target_groups)} групп). "
             "Независимой размеченной позитивной нормы с короткой отсылкой нет: "
             "переносимость эффекта на другие такие нормы этот dev не измеряет. "
             f"Baseline сверился с прежними трассами в {state['meta']['baseline_case_checks']} "
             "сравнениях кейс × стадия.", "",
             "| Представление | Локальный top-3 цели | Цель direct @20 | Цель combined @20 | Цель в бюджете | Все нормы @20 | Все нормы в бюджете | Все нормы кейса | + / − по нормам |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        combined = [row for row in rows if row["variant"] == variant and row["stage"] == "combined"]
        direct = [row for row in rows if row["variant"] == variant and row["stage"] == "direct"]
        target_combined = [row for row in combined if row["gold_norm_id"] == TARGET]
        target_direct = [row for row in direct if row["gold_norm_id"] == TARGET]
        all_cases = sum(all(row["budget_hit"] for row in combined if row["case_id"] == case_id)
                        for case_id in case_ids)
        wins = sum(row["budget_hit"] and not lookup[(row["case_id"], row["gold_norm_id"], "combined", "baseline")]["budget_hit"]
                   for row in combined)
        losses = sum(not row["budget_hit"] and lookup[(row["case_id"], row["gold_norm_id"], "combined", "baseline")]["budget_hit"]
                     for row in combined)
        local = sum(row["target_local_rank"] is not None and row["target_local_rank"] <= 3
                    for row in target_combined)
        lines.append(f"| `{variant}` | {local}/{len(target_cases)} | "
                     f"{sum(row['top20_hit'] for row in target_direct)}/{len(target_cases)} | "
                     f"{sum(row['top20_hit'] for row in target_combined)}/{len(target_cases)} | "
                     f"{sum(row['budget_hit'] for row in target_combined)}/{len(target_cases)} | "
                     f"{sum(row['top20_hit'] for row in combined)}/164 | "
                     f"{sum(row['budget_hit'] for row in combined)}/164 | {all_cases}/129 | +{wins} / −{losses} |")
    lines += ["", "## Изменение выдачи для шести остальных пунктов", "",
              "| Представление | Кейсов с изменившимся top-20 | Кейсов с изменившимся бюджетом | Другие отсылочные пункты в top-20 | В бюджете |",
              "|---|---:|---:|---:|---:|"]
    baseline_by_case = {row["case_id"]: row for row in rows
                        if row["variant"] == "baseline" and row["stage"] == "combined"}
    other_chunk_ids = {row["chunk_id"] for row in state["meta"]["eligible"]
                       if row["norm_id"] != TARGET}
    for variant in VARIANTS:
        by_case = {row["case_id"]: row for row in rows
                   if row["variant"] == variant and row["stage"] == "combined"}
        lines.append(f"| `{variant}` | "
                     f"{sum(row['selected_chunk_ids'] != baseline_by_case[case_id]['selected_chunk_ids'] for case_id, row in by_case.items())}/129 | "
                     f"{sum(row['budget_chunk_ids'] != baseline_by_case[case_id]['budget_chunk_ids'] for case_id, row in by_case.items())}/129 | "
                     f"{sum(bool(other_chunk_ids & set(row['selected_chunk_ids'])) for row in by_case.values())}/129 | "
                     f"{sum(bool(other_chunk_ids & set(row['budget_chunk_ids'])) for row in by_case.values())}/129 |")
    rule_by_case = {row["case_id"]: row for row in rows
                    if row["variant"] == "heading_reference_rule" and row["stage"] == "combined"}
    other_rule_budget = sum(bool(other_chunk_ids & set(row["budget_chunk_ids"]))
                            for row in rule_by_case.values())
    other_baseline_budget = sum(bool(other_chunk_ids & set(row["budget_chunk_ids"]))
                                for row in baseline_by_case.values())
    lines += ["", "У этих шести пунктов нет позитивных gold-указаний. Их смысловые отсылки различаются, "
              "поэтому рост присутствия в контексте нельзя считать улучшением. Для варианта с правилом "
              f"другие отсылочные пункты вошли в бюджет в {other_rule_budget} кейсах вместо "
              f"{other_baseline_budget}; все измеренные выигрыши и потери по gold при этом "
              "совпали с опытом, где менялся только пункт ст. 42."]
    lines += ["", "## Парные изменения относительно baseline", "",
              "| Представление | Новые gold-нормы в бюджете | Потерянные gold-нормы | Строгий ID | Среднее покрытие span | Цель: Δ [95% ДИ] | Все нормы: Δ [95% ДИ] |",
              "|---|---|---|---:|---:|---:|---:|"]
    for variant in VARIANTS[1:]:
        sample = [row for row in rows if row["variant"] == variant and row["stage"] == "combined"]
        baseline = [lookup[(row["case_id"], row["gold_norm_id"], "combined", "baseline")] for row in sample]
        wins = [f"{row['case_id']} ({row['gold_norm_id'].split(':art.', 1)[1]})" for row, old in zip(sample, baseline, strict=True)
                if row["budget_hit"] and not old["budget_hit"]]
        losses = [f"{row['case_id']} ({row['gold_norm_id'].split(':art.', 1)[1]})" for row, old in zip(sample, baseline, strict=True)
                  if old["budget_hit"] and not row["budget_hit"]]
        interval = paired_group_bootstrap([row["budget_hit"] for row in baseline],
                                          [row["budget_hit"] for row in sample],
                                          [row["case_group_id"] for row in sample])
        target_pairs = [(row, old) for row, old in zip(sample, baseline, strict=True)
                        if row["gold_norm_id"] == TARGET]
        target_interval = paired_group_bootstrap([old["budget_hit"] for row, old in target_pairs],
                                                 [row["budget_hit"] for row, old in target_pairs],
                                                 [row["case_group_id"] for row, old in target_pairs])
        lines.append(f"| `{variant}` | {', '.join(wins) or '—'} | {', '.join(losses) or '—'} | "
                     f"{sum(row['strict_budget_hit'] for row in sample)}/164 | "
                     f"{statistics.mean(row['coverage_budget'] for row in sample):.3f} | "
                     f"{target_interval.mean_delta:+.3f} [{target_interval.low:+.3f}; {target_interval.high:+.3f}] | "
                     f"{interval.mean_delta:+.3f} [{interval.low:+.3f}; {interval.high:+.3f}] |")
    lines += ["", "## Какие нормы изменены в индексе", "",
              "| Пункт | Источник первого правила | Gold-указаний в dev |",
              "|---|---|---:|"]
    for item in state["meta"]["eligible"]:
        lines.append(f"| `{item['norm_id']}` | `{item['reference_source_id']}` | "
                     f"{labeled_eligible[item['norm_id']]} |")
    lines += ["", "## Воспроизведение и ограничения", "",
              "Список изменений по каждому кейсу и gold-норме, локальный и глобальный ранг целевого пункта, "
              "строгий ID, покрытие исходного span и точные ID выданных чанков записаны в "
              "`data/analysis/short_reference_prefix_dev_gold_v2.json`. Bootstrap парный по группам "
              "кейсов, 10 000 повторов. Все новые gold-попадания в этом классе относятся к "
              "тому же п. 1 ч. 2 ст. 42, по которому была сформулирована исходная гипотеза; "
              "выбирать по ним новый метод для production нельзя. Другие шесть пунктов не имеют "
              "gold-указаний, но их влияние на остальные 132 gold-указания учитывается.", "",
              "```bash", ".venv/bin/python scripts/eval_short_reference_prefix_dev_v2.py", "```", "",
              f"Корпус m700 fingerprint: `{state['meta']['child_corpus_fingerprint']}`. "
              f"Рейтинг статей SHA-256: `{state['meta']['article_ranking_sha256']}`. "
              f"Аудит кейсов SHA-256: `{state['meta']['audited_cases_sha256']}`. "
              f"Модель: `{state['meta']['model']}`. Бюджет: "
              f"{state['meta']['budget_max_chunks']} элементов / {state['meta']['budget_tokens']} токенов.", "",
              "Хеши входных файлов:", ""]
    for key, value in state["meta"]["input_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    state = evaluate()
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    TRACE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(state), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
