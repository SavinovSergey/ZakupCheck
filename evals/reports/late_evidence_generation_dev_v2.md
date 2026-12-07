# Парная проверка генерации после резервирования полной части · dev v2

Сравнение затрагивает только 20 кейсов, где `reserve_full_part` меняет контекст. Запрос, исходные фрагменты, рейтинг статей и top-20 чанков совпадают внутри каждой пары. Изменена только упаковка evidence. Остальные 109 аудированных кейсов имели одинаковый контекст и в генерацию не включены.

Один запуск локальной модели `T-lite-it-2.1`; temperature=0; seed=42; max_tokens=768; thinking=None. Сервер: `--alias T-lite-it-2.1 --host 127.0.0.1 --port 8080 --threads 12 --ctx-size 8192 -ngl 0`.

Краткий аргумент в `pipeline_request` дословно совпадает с аргументом замороженного retrieval query в 2/20 кейсах. Сравнение плеч остаётся парным, но абсолютное качество ответа не следует трактовать как оценку рабочего end-to-end pipeline.

| Показатель на 20 кейсах | combined | reserve_full_part |
|---|---:|---:|
| `remark` с прошедшими проверку цитатами | 11 | 11 |
| Выбрана gold-норма (часть или её дочерний пункт) | 2 | 2 |
| Выбрана точная gold-норма | 2 | 2 |
| Хотя бы одна точная gold-норма есть в evidence | 4 | 11 |
| Ошибка генерации/пайплайна | 0 | 0 |

Смена выбранной gold-нормы с учётом дочернего пункта: +0 / −0 кейсов.

Между плечами изменились статус в 2/20, выбранный norm_id в 2/20, документальная или нормативная цитата в 4/20 кейсах. Эти изменения сами по себе не означают улучшения. Порядок запуска всегда `combined`, затем `reserve_full_part`, поэтому время генерации не сравнивается.

Суммарные prompt tokens по ответам модели: 68450 (`combined`) и 69282 (`reserve_full_part`).

Из 7 gold-норм, восстановленных именно упаковкой, модель выбрала 0 в варианте `reserve_full_part`.

Все восстановленные нормы представлены 1 полным чанком части длиной 2350 символов, стоящим на местах 11–13 в упакованном контексте. Позиция и объём могут затруднять выбор точного пункта; причинность без отдельного эксперимента с порядком не установлена.

Четыре кейса п. 4 ч. 2 ст. 42 имеют одинаковый текст claim; их результаты нельзя считать четырьмя независимыми проверками поведения модели. В двух других восстановленных кейсах длина claim всего 24 и 25 символов.

| Кейс | Gold | combined: статус / выбранная норма | reserve: статус / выбранная норма |
|---|---|---|---|
| `202600111374001057` | `44FZ:2026-08-04:art.42:ch.2:p.3` | remark / `44FZ:2026-08-04:art.93:ch.2` | remark / `44FZ:2026-08-04:art.93:ch.2` |
| `202600120047002343` | `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202600120047002618` | `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `quote_too_short` |
| `202600125828001918` | `44FZ:2026-08-04:art.7:ch.3` | remark / `44FZ:2026-08-04:art.33:ch.1:p.8` | remark / `44FZ:2026-08-04:art.33:ch.1:p.8` |
| `202600125828001924` | `44FZ:2026-08-04:art.7:ch.3` | remark / `44FZ:2026-08-04:art.33:ch.1:p.8` | remark / `44FZ:2026-08-04:art.33:ch.1:p.8` |
| `202600132489019645` | `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |
| `202600132489020467` | `44FZ:2026-08-04:art.33:ch.1:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202600134025002408` | `44FZ:2026-08-04:art.42:ch.2:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |
| `202600135205001793` | `44FZ:2026-08-04:art.23:ch.6`, `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | remark / `44FZ:2026-08-04:art.27:ch.6` |
| `202600151003002442` | `44FZ:2026-08-04:art.42:ch.2` | remark / `44FZ:2026-08-04:art.33:ch.3` | remark / `44FZ:2026-08-04:art.33:ch.3` |
| `202600170549002380` | `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.2` | remark / `44FZ:2026-08-04:art.33:ch.1:p.2` |
| `202600187298008499` | `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202682203297000189` | `44FZ:2026-08-04:art.42:ch.2:p.4` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | insufficient_evidence / `model_abstained` |
| `202682203297000193` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202682203297000195` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202682203297000199` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `fas_2026_59011823` | `44FZ:2026-08-04:art.31:ch.6` | remark / `44FZ:2026-08-04:art.43:ch.1:p.1` | remark / `44FZ:2026-08-04:art.43:ch.1:p.1` |
| `fas_2026_85001225` | `44FZ:2026-08-04:art.42:ch.2:p.1` | remark / `44FZ:2026-08-04:art.33:ch.3` | remark / `44FZ:2026-08-04:art.33:ch.3` |
| `fas_2026_98006599` | `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `fas_2026_ooz_alfamed_sterrad_asp_001545` | `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |

## Вывод

На этом dev-наборе резерв полной части улучшил доступность нормы в контексте, но не улучшил выбор gold-нормы моделью. В кейсе `202600135205001793` он сменил воздержание на замечание по `art.27:ch.6` вне gold; цитируемый отрывок относится к происхождению товара, а довод — к КТРУ. В кейсе `202682203297000189` замечание вне gold сменилось воздержанием. Рабочий pipeline пока не следует переключать на это правило.

Следующий тест: глубже ранжировать точные пункты внутри уже выбранных статей без реранкера и передавать генератору короткий фрагмент пункта. Отдельный контроль порядка evidence проверит гипотезу, что длинная полная часть на местах 11–13 теряется среди других норм.

`remark` подтверждает только наличие проверяемых цитат; юридическую релевантность и полноту ответа он не доказывает. Выбор точной gold-нормы — диагностическая метрика, а не оценка качества формулировки. Повторяющиеся кейсы одной нормы не являются независимыми.

Подробные ответы и трассы находятся в gitignored `data/analysis/late_evidence_generation_dev_v2.jsonl`.

Воспроизведение:

```bash
.venv/bin/python scripts/materialize_late_evidence_packs_dev_v2.py --check
.venv/bin/python scripts/run_late_evidence_generation_dev_v2.py run
.venv/bin/python scripts/run_late_evidence_generation_dev_v2.py summarize
```

Файл модели: локальный `T-lite-it-2.1-Q5_K_M.gguf` · SHA-256 `5ff7c6c37f3046b92ca65cd16f6161ed47d73395a9c4b9721db11e685d017a38`.

llama.cpp revision: `136887b665180c13c6209a4ce0673637b6cd3afd`.

SHA-256 входов и трассы:

- `data/analysis/late_evidence_packs_combined_dev_v2.jsonl`: `6c5ce5ca5bc28d66905d649723556883287708302d3669eb1383ef698d3be0cb`
- `data/analysis/late_evidence_packs_reserve_full_part_dev_v2.jsonl`: `4d9bf3284956d97e66bb6b3adf03abaaa4530e17d6a7f2791b26a2605a84c402`
- `data/analysis/simple_scenario_dev_gold_v2.jsonl`: `bbe74364f10d80be89443863d604aadb4ba2ca7d9e579d459b595262fbbfe93c`
- `data/analysis/late_evidence_generation_dev_v2.jsonl`: `e995c8ec532043d1a9a909d3b7633c7112c67e5556903acd02d5d4d725ec6d2c`
