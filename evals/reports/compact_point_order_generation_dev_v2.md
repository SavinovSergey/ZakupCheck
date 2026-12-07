# Порядок компактных пунктов в evidence · dev v2

Сравнены те же шесть кейсов, где `compact_all` добавил gold-норму в диагностический контекст. Состав и текст evidence, запрос, исходные фрагменты, рейтинг статей, top-20 и модель одинаковы. Все короткие пункты выбранной части перемещены вместе в начало контекста в их прежнем локальном порядке. Gold не влияет на перестановку.

Модель `T-lite-it-2.1`, temperature=0, seed=42, max_tokens=768, thinking=None.

| На 6 кейсах | Пункты на исходных местах | Блок пунктов первым |
|---|---:|---:|
| Замечание с проверенными цитатами | 1 | 3 |
| Выбрана gold-норма | 0 | 0 |
| Воздержание | 5 | 3 |

| Кейс | Gold | Исходный ответ | Блок пунктов первым |
|---|---|---|---|
| `202600120047002343` | `44FZ:2026-08-04:art.42:ch.2:p.1` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202600134025002408` | `44FZ:2026-08-04:art.42:ch.2:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |
| `202682203297000189` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | remark / `44FZ:2026-08-04:art.42:ch.2:p.3` |
| `202682203297000193` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |
| `202682203297000195` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | remark / `44FZ:2026-08-04:art.33:ch.1:p.1` |
| `202682203297000199` | `44FZ:2026-08-04:art.42:ch.2:p.4` | insufficient_evidence / `model_abstained` | insufficient_evidence / `model_abstained` |

Повторяющиеся кейсы п. 4 ч. 2 ст. 42 принадлежат одной группе. Это диагностический срез, а не оценка качества на 129 кейсах.

Покейсовые ответы: gitignored `data/analysis/compact_point_order_generation_dev_v2.jsonl`.

Воспроизведение:

```bash
.venv/bin/python scripts/eval_compact_point_order_generation_dev_v2.py run
.venv/bin/python scripts/eval_compact_point_order_generation_dev_v2.py summarize
```

SHA-256 входов:

- `compact_trace`: `97b73d6d0a178872e1344656520495ad2e6d25585c5b289b021dd4b105b35f4c`
- `compact_responses`: `1cbd93f98f7a860cd5e9c365f0bf56b6d5cb7162ecd2e74d1e8f53add63d4d7c`
- `reordered_responses`: `8b651ff57093b40ced53e7cb4b6684a2559a9237c9db0def8c7a724f43f69262`
