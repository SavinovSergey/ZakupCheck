"""Audit the frozen v20 art.42 p.4 signal by complaint-text template.

This is a dev-only diagnostic of saved results, not another retrieval variant.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from scripts.query_features_v14 import prepare


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/analysis/norm_sibling_contrast_v20"
QUERIES = ROOT / "data/analysis/article_condition_queries.jsonl"
OUT = ROOT / "data/analysis/norm_role_signal_v21"
REPORT = ROOT / "evals/reports/norm_role_signal_v21.md"
P4 = "44FZ:2026-08-04:art.42:ch.2:p.4"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def template_key(argument):
    """Mask all digits so notice numbers do not split otherwise identical arguments."""
    return " ".join(re.sub(r"\d+", "0", argument.lower()).split())


def cue_excerpts(argument):
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", argument)
            if "критери" in p.lower() and "оценк" in p.lower()]


def main():
    queries = {r["case_id"]: r for r in read_jsonl(QUERIES) if r["split"] == "dev"}
    signals = read_jsonl(SOURCE / "signals.jsonl")
    cases = read_jsonl(SOURCE / "cases.jsonl")
    by_case = {(r["case_id"], r["method"], r["slots"]): r for r in cases}
    assert len({r["case_id"] for r in cases}) == 129
    assert len(by_case) == len(cases)
    assert len(signals) == 122

    groups = defaultdict(list)
    rows = []
    for signal in signals:
        if not signal["cue"]:
            continue
        cid = signal["case_id"]
        argument = prepare(queries[cid]["blind_query"])["argument"]
        key = template_key(argument)
        template_id = hashlib.sha256(key.encode()).hexdigest()[:12]
        before = by_case[cid, "baseline", 20]
        after = by_case[cid, "both025", 20]
        before30 = by_case[cid, "baseline", 30]
        after30 = by_case[cid, "both025", 30]
        row = dict(
            case_id=cid, case_group_id=signal["case_group_id"],
            template_id=template_id, gold_p4=signal["gold_p4"],
            gold_siblings=signal["gold_siblings"],
            p4_in_baseline_pool=signal["p4_in_baseline_pool"],
            p4_found_baseline_20=P4 in before["found"],
            p4_found_both025_20=P4 in after["found"],
            p4_found_baseline_30=P4 in before30["found"],
            p4_found_both025_30=P4 in after30["found"],
            new_chunks_20=[x for x in after["selected"] if x not in before["selected"]],
            removed_chunks_20=[x for x in before["selected"] if x not in after["selected"]],
            p4_rank_before=before["p4_rank"], p4_rank_after=after["p4_rank"],
            cue_excerpts=cue_excerpts(argument),
        )
        assert row["cue_excerpts"]
        groups[template_id].append(row)
        rows.append(row)

    assert len(rows) == 19
    assert len(groups) == 10
    assert sorted(len(v) for v in groups.values()) == [1] * 7 + [2, 4, 6]
    assert all(len({r["gold_p4"] for r in group}) == 1 for group in groups.values())
    grouped = []
    for tid, group in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        grouped.append(dict(template_id=tid, n_cases=len(group),
                            case_ids=[r["case_id"] for r in group],
                            gold_p4=group[0]["gold_p4"],
                            baseline_p4_found_20=sum(r["p4_found_baseline_20"] for r in group),
                            both025_p4_found_20=sum(r["p4_found_both025_20"] for r in group),
                            new_p4_context_20=sum(r["p4_found_both025_20"] and
                                                  not r["p4_found_baseline_20"] for r in group)))
    gold = [g for g in grouped if g["gold_p4"]]
    assert len(gold) == 5
    assert sum(g["new_p4_context_20"] for g in gold) == 10
    assert sum(bool(g["new_p4_context_20"]) for g in gold) == 2
    assert all(g["baseline_p4_found_20"] == 1 for g in gold if g["n_cases"] == 1)

    OUT.mkdir(exist_ok=True)
    (OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (OUT / "templates.json").write_text(json.dumps(grouped, ensure_ascii=False, indent=2) + "\n")
    (OUT / "manifest.json").write_text(json.dumps({
        "inputs": {str(path.relative_to(ROOT)): sha(path) for path in
                   (QUERIES, SOURCE / "cases.jsonl", SOURCE / "signals.jsonl")},
        "method": "lowercase, replace each digit run with 0, collapse whitespace, exact equality",
        "outputs": {name: sha(OUT / name) for name in ("cases.jsonl", "templates.json")},
    }, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# Аудит сигнала ст. 42 ч. 2 п. 4 · dev v21", "",
        "Использованы сохранённые результаты v20 для 129 dev-кейсов, фиксированные top-5 статей "
        "и контекст 20 чанков / 3000 оценочных токенов. Поиск заново не обучался и не настраивался; "
        "holdout не использован.", "",
        "## Независимость формулировок", "",
        "Шаблон довода: нижний регистр, каждая последовательность цифр заменена на `0`, "
        "пробелы нормализованы; затем строгое совпадение полного текста довода. "
        "Это диагностическая группировка, а не случайная выборка для проверки качества.", "",
        "| Срез | Кейсы | Шаблоны | Новые gold п. 4 в контексте | Шаблоны с приростом |",
        "|---|---:|---:|---:|---:|",
        f"| Gold п. 4, сигнал сработал | {sum(g['n_cases'] for g in gold)} | {len(gold)} | "
        f"{sum(g['new_p4_context_20'] for g in gold)} | "
        f"{sum(bool(g['new_p4_context_20']) for g in gold)} |",
        f"| Без gold п. 4, сигнал сработал | {sum(g['n_cases'] for g in grouped if not g['gold_p4'])} | "
        f"{sum(not g['gold_p4'] for g in grouped)} | — | — |", "",
        "Шесть выигрышей принадлежат одному тексту жалобы с разными номерами закупок; "
        "ещё четыре — другому. Три остальные независимые формулировки с gold п. 4 "
        "уже покрывались базовым контекстом. После дедупликации прирост наблюдается "
        "в 2 из 5 gold-шаблонов; новых формулировок для проверки обобщения здесь нет.", "",
        "| Размер gold-шаблона | Шаблонов | База: найден п. 4 | both025: найден п. 4 |",
        "|---:|---:|---:|---:|",
    ]
    for size in (1, 4, 6):
        sub = [g for g in gold if g["n_cases"] == size]
        lines.append(f"| {size} | {len(sub)} | "
                     f"{sum(bool(g['baseline_p4_found_20']) for g in sub)} | "
                     f"{sum(bool(g['both025_p4_found_20']) for g in sub)} |")
    lines += ["", "## Срабатывания без gold п. 4", "",
              "Шесть кейсов образуют пять текстовых шаблонов. Ниже указана роль слов, "
              "вызвавших сигнал, по исходному доводу. Это аудит разметки и цитат, "
              "не юридическая переоценка gold.", "",
              "| Кейс(ы) | Gold | Почему сработал сигнал | Новая цитата п. 4 при 20 чанках |",
              "|---|---|---|---:|",
              "| `202600120047002401` | ст. 42 ч. 2 п. 1 | Речь об описании пульта в ТЗ; «оценка заявки» упомянута как возможное следствие неопределённости. | да |",
              "| `202600125828001920`, `202600125828001922` | ст. 7 ч. 3 | Слова стоят в названии файла «Критерии оценки заявок.docx»; довод о противоречии в информации. | нет |",
              "| `202600132489018861` | ст. 31 ч. 6 | Довод о требовании к подтверждению опыта участника; присутствует формулировка критерия оценки. | нет |",
              "| `202600141185001580` | ст. 42 ч. 2 п. 3 | Слова стоят в общем перечне содержания извещения; спор о составе заявки. | да |",
              "| `fas_2026_59011823` | ст. 31 ч. 6 | Оспаривается условие об опыте участника; текст подробно обсуждает порядок оценки. | нет |", "",
              "В двух строках с «да» добавлен точный чанк п. 4: «порядок рассмотрения и оценки "
              "заявок на участие в конкурсах». Он вытеснил чанки ст. 31 ч. 1 п. 1 и ст. 43 ч. 7; "
              "gold-нормы в этих кейсах не потеряны. Gold указывает на соседние пункты. "
              "Это риск отвлекающей цитаты, но отсутствие gold само по себе не доказывает её юридическую "
              "неприменимость. У двух жалоб по ст. 7 и у двух по ст. 31 сигнал может отражать реальную "
              "смежную тему, поэтому ручная разметка применимости потребует отдельного эксперта.", "",
              "## Вывод", "",
              "Результат v20 подтверждает подъём п. 4 в двух повторяющихся шаблонах довода. "
              "Данных о приросте на новом типе довода нет: все три другие gold-формулировки п. 4 "
              "база уже находила. Правило остаётся исследовательским; включать его в рабочий "
              "pipeline или оценивать на holdout по этим цифрам преждевременно.", "",
              "## Воспроизведение", "", "```bash",
              " .venv/bin/python -m scripts.audit_norm_role_signal_v21".strip(), "```", "",
              "Покейсовые данные и хеши входов: `data/analysis/norm_role_signal_v21/`.", ""]
    REPORT.write_text("\n".join(lines))
    print(REPORT)


if __name__ == "__main__":
    main()
