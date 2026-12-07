# Карта исследований ZakupCheck

Числа из разных строк ниже относятся к **разным входам и наборам кейсов**;
сравнивать их напрямую нельзя. Исходные жалобы, извещения и подробные trace
хранятся в gitignored `data/analysis/` и `data/raw/`. Публичный benchmark
`v1.0.0` на Hugging Face содержит только прежние 52 dev / 22 eval кейса.

| Серия | Основной вход и выборка | Начать с | Статус |
|---|---|---|---|
| Текущий поиск статей | полный довод + проверенное условие, 137 проверенных dev / 50 holdout | [итог dev](article_selection_dev_final.md), [holdout](article_selection_holdout_full_query.md), [воспроизводимость](../../docs/reproducibility.md) | Hit@5 129/137, Recall@5 0.8905 на dev; 48/50 и 0.8900 на holdout. В рабочий CLI не включён |
| Поиск точных норм | фиксированные top-5 статей, 129 dev /164 gold-нормы части или пункта | [основной вариант v8](norm_lexical_overlap_v8.md), [ошибки](norm_quadrants_current_v18.md), [top-10 статей](norm_top10_articles_v13.md) | 108/164 норм в диагностическом контексте 20/3000; dev-only, не подключён к генератору |
| Поздние гипотезы по нормам | та же dev-когорта | [контраст соседних пунктов](norm_sibling_contrast_v20.md), [аудит](norm_role_signal_v21.md), [фокус довода](claim_focus_v22.md) | Точечные/post-hoc результаты и неудачные варианты; не заменяют v8 как базу |
| Прежний выбор статей | довод + условие, 139 dev / 50 holdout, карточный BM25 | [dev-RRF](article23_cards_dev.md), [holdout](article_rrf_holdout.md), [ранний реранкинг](article_rerank_top15_top20_full_dev.md) | Исторические Hit@10 132/139 и 46/50; не смешивать с нынешними 137/50 |
| Диагностика прежнего article-stage | те же 139 dev | [базовое сравнение](article_condition_retrieval.md), [ошибки источников](article_condition_source_errors.md), [секции ст. 42](article42_sections_dev.md), [ст. 7](article7_f1_dev.md) | Исследовательские абляции по dev |
| Формирование нового набора | жалоба ↔ извещение | [сводный состав](simple_scenario_combined.md), [пары и локаторы](simple_article_dataset.md), [отбор условий](document_condition_subset.md) | Тексты и разметка локальны |
| Прежний retrieval чанков | 52 dev / 22 eval, довод без условия | [общий анализ](retrieval_error_analysis.md), [гибрид](article_shortlist_fusion.md), [evidence](evidence_selection.md) | Исторический frozen pipeline, не нынешний article-RRF |
| Чанкинг и baseline E | прежний набор | [A/B чанкинга](chunking_ab_comparison.md), [Baseline E](baseline_e.md) | Отдельные исследования |
| Генерация замечаний | отдельные dev-кейсы | [вертикальный срез](grounded_vertical_slice.md), [10 доводов](generation_model_comparison_10_dev.md) | Сквозное качество не подтверждено |

Остальные файлы этой папки — подробные абляции, отчёты по моделям и анализ
ошибок. `python scripts/replay_article_rrf.py` пересчитывает **только прежний**
обезличенный dev-snapshot 139 кейсов. Для нынешних 137/50 метрик статей и
129-кейсной оценки норм нужны локальные входы и trace; чистый клон их не
воспроизведёт. См. [ограничения и контрольные суммы](../../docs/reproducibility.md).
