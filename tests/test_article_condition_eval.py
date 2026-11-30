from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.run_article_condition_eval as experiment
from index.article_cards import ArticleCard
from scripts.run_article_condition_eval import ci, latency, load_dev_lock


def test_latency_includes_dense_encoding_and_fusion_inputs() -> None:
    item = {"timings_ms": {"dense_query": 4.0, "structural.dense": 1.0,
                           "summary.dense": 2.0, "structural.bm25": 3.0,
                           "summary.bm25": 5.0, "rerank_pool": 100.0,
                           "rerank_all": 120.0, "chunk_baseline": 220.0}}
    assert latency(item, "dense") == 7
    assert latency(item, "bm25") == 8
    assert latency(item, "rrf") == 15
    assert latency(item, "rerank_pool") == 115
    assert latency(item, "chunk_baseline") == 220


def test_bootstrap_is_paired_by_case_group() -> None:
    baseline = [{"hit": 0.0, "recall": 0.0, "ndcg": 0.0}] * 3
    candidate = [{"hit": 1.0, "recall": 1.0, "ndcg": 1.0}] * 3
    intervals = ci(baseline, candidate, ["g1", "g1", "g2"])
    assert intervals["hit"]["mean_delta"] == 1.0
    assert intervals["hit"]["low"] == pytest.approx(1.0)
    assert intervals["hit"]["high"] == pytest.approx(1.0)


def test_holdout_requires_frozen_eligible_dev_winner(tmp_path) -> None:
    path = tmp_path / "dev.json"
    with pytest.raises(ValueError, match="locked"):
        load_dev_lock(path)
    path.write_text('{"split":"dev","winner":"rerank_all"}', encoding="utf-8")
    with pytest.raises(ValueError, match="eligible"):
        load_dev_lock(path)
    path.write_text('{"split":"dev","winner":"rrf"}', encoding="utf-8")
    assert load_dev_lock(path)["winner"] == "rrf"


def test_complete_report_can_be_built_from_offline_cached_scores(tmp_path: Path, monkeypatch) -> None:
    row = {"case_id": "c", "case_group_id": "g", "split": "dev", "gold_articles": ["33"],
           "citation_group": "correct", "mixed_refs": False,
           "blind_truncated": False, "raw_truncated": False}
    cards = {kind: [ArticleCard("art.33", "art.33", f"{kind}:33", kind, "text", "sha"),
                    ArticleCard("art.42", "art.42", f"{kind}:42", kind, "text", "sha")]
             for kind in ("structural", "summary")}
    fingerprint = {"corpus_sha256": "corpus", "cards": {"structural": "s", "summary": "m"},
                   "query_version": "test"}
    ranks = {method: ["art.33", "art.42"] for method in
             ("structural.dense", "summary.dense", "dense", "structural.bm25", "summary.bm25", "bm25", "rrf")}
    timing = {"dense_query": 1, "structural.dense": 1, "summary.dense": 1,
              "structural.bm25": 1, "summary.bm25": 1}
    state = {"fingerprint": fingerprint, "rows": {
        f"c:{variant}": {"rankings": ranks, "pool": ["art.33", "art.42"], "timings_ms": timing}
        for variant in ("blind", "raw")}}
    ce = {"fingerprint": fingerprint, "rows": {
        f"c:{variant}": {"ce_pairs_over_limit": 0,
                         "structural_pool_scores": {"structural:33": 2.0, "structural:42": 1.0},
                         "summary_pool_scores": {"summary:33": 2.0, "summary:42": 1.0},
                         "rerank_pool": ["art.33", "art.42"], "rerank_all": ["art.33", "art.42"],
                         "chunk_baseline": ["art.33", "art.42"],
                         "pool_ms": 10, "all_ms": 12, "baseline_ms": 20}
        for variant in ("blind", "raw")}}
    state_path, ce_path = tmp_path / "state.json", tmp_path / "ce.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    ce_path.write_text(json.dumps(ce), encoding="utf-8")
    (tmp_path / "evals/reports").mkdir(parents=True)
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    monkeypatch.setattr(experiment, "eligible_rows", lambda *_: [row])
    monkeypatch.setattr(experiment, "load_cards", lambda *_: cards)
    monkeypatch.setattr(experiment, "fingerprint", lambda *_: fingerprint)
    args = SimpleNamespace(split="dev", queries=tmp_path / "queries", edition_dir=tmp_path,
                           summaries=tmp_path / "summaries", state=state_path, ce_cache=ce_path,
                           out=tmp_path / "out.jsonl", report=tmp_path / "report.json",
                           batch_size=8)
    experiment.report(args)
    summary = json.loads(args.report.read_text(encoding="utf-8"))
    assert summary["n_cases"] == 1
    assert summary["methods"]["blind"]["rerank_pool"]["hit_count"] == 1
    assert summary["error_categories"]["pool_absent"] == 0
    assert (tmp_path / "evals/reports/article_condition_retrieval.md").is_file()
    row["split"] = "holdout"
    monkeypatch.setattr(experiment, "load_dev_lock", lambda *_: {"winner": "rrf", "ce_batch_size": 8})
    args.split = "holdout"
    args.dev_report = tmp_path / "dev-lock.json"
    args.out = tmp_path / "holdout-out.jsonl"
    args.report = tmp_path / "holdout-report.json"
    experiment.report(args)
    holdout = json.loads(args.report.read_text(encoding="utf-8"))
    assert holdout["active_methods"] == ["rrf", "chunk_baseline"]
    assert (tmp_path / "evals/reports/article_condition_retrieval_holdout.md").is_file()
