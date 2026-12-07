# Генерация с компактными точными пунктами · dev v2

Сравнены шесть кейсов, где `compact_all` добавил gold-норму в диагностический контекст по сравнению с `combined`. Контроль — прежний `reserve_full_part`, который также содержит эти gold-нормы. Запрос, исходные фрагменты, рейтинг статей и модель одинаковы. В новом плече полная часть заменена набором коротких точных пунктов, поэтому меняются длина и порядок evidence. Gold служит выбору диагностической когорты и оценке, не сборке пакета.

Модель `T-lite-it-2.1`, temperature=0, seed=42, max_tokens=768, thinking=None.

| На 6 кейсах | Полная часть | Короткие пункты |
|---|---:|---:|
| Замечание с проверенными цитатами | 1 | 1 |
| Выбрана gold-норма | 0 | 0 |
| Воздержание | 5 | 5 |

| Кейс | Gold | Полная часть | Короткие пункты | Число коротких пунктов |
|---|---|---|---|---:|
| `202600120047002343` | `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` | 4 |
| `202600134025002408` | `44FZ:2026-08-04:art.42:ch.2:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | 3 |
| `202682203297000189` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` | 4 |
| `202682203297000193` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` | 4 |
| `202682203297000195` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` | 4 |
| `202682203297000199` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` | 4 |

Повторяющиеся кейсы п. 4 ч. 2 ст. 42 относятся к одной группе, поэтому шесть строк не равны шести независимым проверкам.

Покейсовые ответы: gitignored `data/analysis/compact_point_generation_dev_v2.jsonl`.

Воспроизведение:

```bash
.venv/bin/python scripts/eval_compact_point_generation_dev_v2.py run
.venv/bin/python scripts/eval_compact_point_generation_dev_v2.py summarize
```

SHA-256 входов:

- `compact_trace`: `97b73d6d0a178872e1344656520495ad2e6d25585c5b289b021dd4b105b35f4c`
- `reserve_packs`: `4d9bf3284956d97e66bb6b3adf03abaaa4530e17d6a7f2791b26a2605a84c402`
- `reserve_responses`: `e995c8ec532043d1a9a909d3b7633c7112c67e5556903acd02d5d4d725ec6d2c`
- `compact_responses`: `1cbd93f98f7a860cd5e9c365f0bf56b6d5cb7162ecd2e74d1e8f53add63d4d7c`
