# Влияние порядка evidence на генерацию · dev v2

Семь кейсов выбраны потому, что прежний `reserve_full_part` добавил gold-норму в контекст по сравнению с `combined`. В новом плече тот же полный чанк части переставлен на первое место. Состав evidence, запрос, исходные фрагменты, рейтинг статей, top-20 и модель неизменны. Gold не использовался при перестановке. Это диагностический срез, а не оценка качества на 129 кейсах.

Модель `T-lite-it-2.1`, temperature=0, seed=42, max_tokens=768, thinking=None.

| На 7 кейсах | Полная часть на исходном месте | Полная часть первой |
|---|---:|---:|
| Замечание с проверенными цитатами | 2 | 3 |
| Выбрана gold-норма | 0 | 0 |
| Воздержание | 5 | 4 |

| Кейс | Gold | Исходное место части | Исходный ответ | Часть первой |
|---|---|---:|---|---|
| `202600120047002343` | `44FZ:2026-08-04:art.42:ch.2:p.1` | 13 | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202600134025002408` | `44FZ:2026-08-04:art.42:ch.2:p.1` | 11 | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |
| `202600151003002442` | `44FZ:2026-08-04:art.42:ch.2` | 12 | remark / `44FZ:2026-08-04:art.33:ch.3` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |
| `202682203297000189` | `44FZ:2026-08-04:art.42:ch.2:p.4` | 12 | insufficient_evidence / `model_abstained` | remark / `44FZ:2026-08-04:art.42:ch.2` |
| `202682203297000193` | `44FZ:2026-08-04:art.42:ch.2:p.4` | 12 | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202682203297000195` | `44FZ:2026-08-04:art.42:ch.2:p.4` | 12 | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202682203297000199` | `44FZ:2026-08-04:art.42:ch.2:p.4` | 12 | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |

Покейсовые ответы: gitignored `data/analysis/evidence_order_generation_dev_v2.jsonl`.

Воспроизведение:

```bash
.venv/bin/python scripts/eval_evidence_order_generation_dev_v2.py run
.venv/bin/python scripts/eval_evidence_order_generation_dev_v2.py summarize
```

SHA-256 входов:

- `reserve_packs`: `4d9bf3284956d97e66bb6b3adf03abaaa4530e17d6a7f2791b26a2605a84c402`
- `reserve_responses`: `e995c8ec532043d1a9a909d3b7633c7112c67e5556903acd02d5d4d725ec6d2c`
- `gold_labels`: `bbe74364f10d80be89443863d604aadb4ba2ca7d9e579d459b595262fbbfe93c`
- `reordered_responses`: `ed54c8238cb2bdf34f7d7bc7dd41740e4d83b28cc78801976fee2842948543e0`
