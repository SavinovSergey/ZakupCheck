# Карта исследований ZakupCheck

Числа из разных строк ниже относятся к **разным входам и наборам кейсов**;
сравнивать их напрямую нельзя. Исходные жалобы, извещения и подробные trace
хранятся в gitignored `data/analysis/` и `data/raw/`. Публичный benchmark
`v1.0.0` на Hugging Face содержит только прежние 52 dev / 22 eval кейса.

| Серия | Основной вход и выборка | Начать с | Статус |
|---|---|---|---|
| Текущий поиск статей | довод + проверенное условие, 139 dev / 50 holdout | [итоговый dev-RRF](article23_cards_dev.md), [однократный holdout](article_rrf_holdout.md), [воспроизводимость](../../docs/reproducibility.md) | Article Hit@10: dev 132/139, holdout 46/50; без подбора по holdout |
| Диагностика текущего поиска | те же 139 dev | [базовое сравнение](article_condition_retrieval.md), [ошибки источников](article_condition_source_errors.md), [ошибки RRF](article_condition_rrf_errors.md), [секции ст. 42](article42_sections_dev.md), [ст. 7](article7_f1_dev.md) | Исследовательские абляции по dev |
| Реранкинг статей | те же 139 dev, RRF как база | [полный top-15/top-20](article_rerank_top15_top20_full_dev.md) | Проверен и отклонён для первого этапа |
| Формирование нового набора | жалоба ↔ извещение | [сводный состав](simple_scenario_combined.md), [пары и локаторы](simple_article_dataset.md), [отбор условий](document_condition_subset.md) | Тексты и разметка локальны |
| Прежний retrieval чанков | 52 dev / 22 eval, довод без условия | [общий анализ](retrieval_error_analysis.md), [гибрид](article_shortlist_fusion.md), [evidence](evidence_selection.md) | Исторический frozen pipeline, не нынешний article-RRF |
| Чанкинг и baseline E | прежний набор | [A/B чанкинга](chunking_ab_comparison.md), [Baseline E](baseline_e.md) | Отдельные исследования |
| Генерация замечаний | отдельные dev-кейсы | [вертикальный срез](grounded_vertical_slice.md), [10 доводов](generation_model_comparison_10_dev.md) | Сквозное качество не подтверждено |

Остальные файлы этой папки — подробные абляции, отчёты по моделям и анализ
ошибок. Для точного пересчёта **текущих** Hit/Recall/NDCG не нужны модели:
`python scripts/replay_article_rrf.py`. Для полного повторного поиска нужны
новый проверенный release обработанных входов и зафиксированные веса; см.
[ограничения и контрольные суммы](../../docs/reproducibility.md).
