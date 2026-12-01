# Воспроизведение результатов поиска статей

Здесь разделены **пересчёт опубликованных метрик** и **новый модельный прогон**.
Это не одно и то же. Первый путь уже работает на чистом клоне, второй пока
требует локальные подготовленные данные и станет публичным после отдельного
privacy-reviewed релиза. Ниже речь о текущем поиске статей по доводу и
оспариваемому условию, а не о более раннем поиске чанков и не о генерации
юридического замечания.

## Какой результат зафиксирован

Исследовательский набор: 139 `dev`-доводов (128 групп), 50 `holdout`-доводов
(49 групп). Вход: `blind` или `raw` довод плюс один и тот же проверенный
фрагмент `claim`. Закон: редакция `2026-08-04`, 84 действующие статьи.
Ранжирование: `Roflmax/bge-m3-russian-legal` по смысловым карточкам,
BM25 по структурным и смысловым карточкам; BM25-рейтинги карточек объединены
article-level RRF. Далее RRF dense/BM25 с `k=30`, весами `1:1`.

Исключения в поисковых представлениях: статья 42 разбита на секции до 1500
символов; к статье 7 добавлена одна тематическая карточка `f1`; статья 23
представлена исходным текстом и узкой КТРУ-карточкой только для dense. Эти
карточки не служат юридическими цитатами. Cross-encoder **не входит** в эту
конфигурацию: на полном dev он снизил Hit@10 до 115/139 (top-15) или 98/139
(top-20), см. [контроль](../evals/reports/article_rerank_top15_top20_full_dev.md).

| Запрос / метод | Hit@10 | Recall@10 | NDCG@10 | All-hit@10 |
|---|---:|---:|---:|---:|
| blind / summary dense | 115/139 | 0.777 | 0.474 | 100/139 |
| blind / BM25 | 107/139 | 0.704 | 0.423 | 89/139 |
| blind / RRF | **132/139** | **0.910** | **0.568** | **120/139** |
| raw / RRF | 132/139 | 0.912 | 0.581 | 121/139 |

Это результат **dev**, доработанный после просмотра его ошибок. После фиксации
конфигурации выполнен один holdout-прогон: blind/RRF Hit@10 `46/50`, Recall@10
`0.860`, NDCG@10 `0.541`; полный агрегированный
[отчёт](../evals/reports/article_rrf_holdout.md). Семь holdout-пар происходят
из прежнего eval, поэтому проверка не полностью внешняя. Эти числа не являются
оценкой правильности юридических выводов.

## Путь A: точный пересчёт метрик без моделей

```bash
git clone https://github.com/SavinovSergey/ZakupCheck.git
cd ZakupCheck
python scripts/replay_article_rrf.py
```

Команда использует [текстово-обезличенный snapshot](../evals/snapshots/article_rrf_dev.json)
с gold-статьями и top-10 рейтингами по 139 dev-кейсам. В нём нет текстов
жалоб, условий, локальных путей, идентификаторов жалоб или holdout. Case/group
ID заменены локальными порядковыми ID. Скрипт пересчитывает Hit, Recall,
NDCG и all-hit на @3/@5/@10 и проверяет совпадение с зафиксированными
агрегатами. SHA-256 snapshot:
`a8ce54775463320383f875535ec087f090e74b4d0df5424be656fefec2234b4d`.
Это **replay оценивания**, не повтор инференса.

При наличии оригинальных локальных trace автор может проверить происхождение
snapshot и убедиться, что он не меняется:

```bash
python scripts/replay_article_rrf.py --export-local
```

Существующий snapshot не перезаписывается, если экспорт отличается.

## Путь B: полный пересчёт поиска по подготовленным данным

Требуются Python 3.11+, `pip install -e '.[dev,retrieval]'`, локальные веса
`Roflmax/bge-m3-russian-legal` (здесь использована ревизия
`9bbbe3234850a9a5cdd3aeb62b9dbc1eb1f2563f` по локальной HF-метаинформации)
и три **точно совпадающих** входа:

| Вход | Ожидаемый SHA-256 | Публичен сейчас? |
|---|---|---|
| `data/law/2026-08-04/norm_units.jsonl` | `c8287339c1139fda5853322658c3909121f3b7dbd14aff99c49146ab71a610df` | Нет; код загрузки и парсинга есть |
| `data/analysis/article_summaries_deepseek.jsonl` | `d0fca983b02b01a1207da3dc0be012462d93e3bed8efa514d1ec099377519749` | Нет; сводки сгенерированы однажды |
| `data/analysis/article_condition_queries.jsonl` | `1c0a70d71a732e0d84e9cb9601d73ca6020ef1a6514dbb0884d6b0ca8d6daf89` | Нет; содержит исходные жалобы/условия и holdout |

У автора полный прогон без CE и без промежуточных экспериментальных trace:

```bash
python scripts/run_frozen_article_rrf.py \
  --dense-model data/analysis/models/bge-m3-russian-legal \
  --verify-trace data/analysis/article23_cards_dev.json \
  --out data/analysis/frozen_article_rrf_recheck.json
```

`--verify-trace` опционален: он сверяет top-10 каждого запроса с сохранённым
исследовательским trace. `--max-cases 1` полезен для smoke-run, но его метрики
не являются итоговыми. На другой машине без локального trace надо убрать
`--verify-trace`. Скрипт проверяет хеш корпуса и итоговых карточек, но точное
побитовое совпадение dense-рангов также зависит от версии весов и библиотек.
Для загрузки зафиксированных весов можно использовать Python API
`huggingface_hub.snapshot_download` с указанной выше ревизией и локальным
каталогом `data/analysis/models/bge-m3-russian-legal`.

Локальный кандидат набора входов, уже отделённый от holdout и исходных путей,
создаётся так:

```bash
python scripts/prepare_article_repro_release.py
```

Он лежит в gitignored `data/public/article_rrf_unreviewed/`, содержит
`dev_queries.jsonl`, `norm_units.jsonl`, `article_summaries.jsonl` и
`manifest.json` с SHA-256. С ним можно повторить модельный запуск, указав
`--queries`, `--summaries` и `--edition-dir` (в последнем каталоге должен быть
`norm_units.jsonl`):

```bash
python scripts/run_frozen_article_rrf.py \
  --queries data/public/article_rrf_unreviewed/dev_queries.jsonl \
  --summaries data/public/article_rrf_unreviewed/article_summaries.jsonl \
  --edition-dir data/public/article_rrf_unreviewed \
  --dense-model data/analysis/models/bge-m3-russian-legal \
  --verify-snapshot \
  --out data/analysis/frozen_article_rrf_recheck.json
```

`--verify-snapshot` сравнит top-10 каждого dev-запроса с открытым snapshot.
На локальном кандидате выполнен полный прогон 139 кейсов (278 вариантов
запроса): все три top-10 рейтинга совпали со snapshot, агрегаты из таблицы
выше воспроизведены. Это проверка **на той же машине и тех же весах**;
публичный независимый повтор возможен после релиза входов.
Для автора однократный запуск на замороженном holdout (без dev trace и без
ограничения числа кейсов) выполнялся отдельно:

```bash
python scripts/run_frozen_article_rrf.py --split holdout \
  --dense-model data/analysis/models/bge-m3-russian-legal \
  --out data/analysis/frozen_article_rrf_holdout.json
python scripts/report_frozen_article_holdout.py
```

Команда проверяет хеши исходных запросов, сводок, корпуса и карточек, размеры
split и отсутствие пересечения групп. Она откажется перезаписывать существующий
holdout trace. В git входит только агрегированный отчёт, не покейсовый trace.
**Кандидат нельзя загружать в облако без ручного privacy/licensing
review**: идентификаторы и исходные пути удалены, но тексты запросов пока
не обезличены гарантированно. Скрипт не перезаписывает готовый каталог и не
публикует файлы.

Опубликованный сейчас [HF benchmark `v1.0.0`](https://huggingface.co/datasets/SergeySavinov/zakupcheck-44fz-retrieval-benchmark/tree/v1.0.0)
содержит **другой** набор — 52 dev и 22 eval. Из него нельзя восстановить
139 новых запросов, сводки статей или новые результаты. В частности,
перезапуск DeepSeek не гарантирует ту же сводку.

## Что нужно для публичного полного повторения

Отдельный неизменяемый release должен содержать: (1) обработанные `dev`
запросы `blind_query`/`raw_query`, `gold_articles`, `case_group_id` и
`edition_id`; (2) проверенную редакцию корпуса; (3) 84 замороженные сводки;
(4) manifest с SHA-256 и revision весов dense-модели. Holdout хранить отдельно
от dev и не публиковать его gold до однократной внешней оценки. Тексты
жалоб/условий в таком release необходимо проверить на персональные данные,
реквизиты и права на распространение. Автоматическое обезличивание меняет
запрос и может изменить ранги, поэтому после него нужен **новый** прогон;
нельзя просто объявить старые числа воспроизведёнными. Ничего из этих
локальных текстов нынешний snapshot не публикует.

История экспериментов и контрольные отчёты находятся в
[`evals/reports/`](../evals/reports/), итоговая dev-абляция —
[статья 23 и RRF](../evals/reports/article23_cards_dev.md). Старый frozen
chunk/evidence pipeline с cross-encoder — отдельная серия экспериментов на
52/22; смешивать её оценки с нынешними 139 кейсами нельзя.

Перед публикацией кода нужно включить в коммит не только этот документ и
snapshot, но и пока неотслеживаемые зависимости нового CLI:
`src/index/article_cards.py`, `src/index/article_condition.py`,
`scripts/run_article_condition_eval.py`, `scripts/eval_article42_sections.py`,
`scripts/eval_article7_verbatim.py`, `scripts/eval_article7_thematic_cards.py`,
`scripts/analyze_article7_facets.py`, `scripts/eval_article23_cards.py`, а
также новые `scripts/{replay_article_rrf,run_frozen_article_rrf,prepare_article_repro_release}.py`
и их тесты. До коммита этих файлов чистый клон не сможет выполнить модельный
прогон, даже если данные будут опубликованы.
