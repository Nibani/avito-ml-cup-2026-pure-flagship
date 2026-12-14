# Avito ML Cup 2026 — Чистый ансамбль и проект (финальный флагман 08.12, 100% своя разработка)

> **Полный самодостаточный архив с бинарными компонентами моделей (`models/*.npz`, `layout/*.npz`, ~832 МБ):** прикреплён в [GitHub Releases (`v1.0`)](https://github.com/Nibani/avito-ml-cup-2026-pure-flagship/releases/tag/v1.0) — файл `Avito_Gen45_Pure_Flagship_Project_0812.zip`. В этом репозитории лежат все исходники (`code/`) и JSON-манифесты/отчёты (`models/`, `layout/`).


Самодостаточный архив финального чистого ансамбля (`100%` собственная разработка, `0%` внешних пакетов): обученные компоненты моделей, разметка, манифесты/отчёты и исходный код всех этапов (`Stage-1`, `Stage-2`, `Val-FT`, `Level-3`). Готовые `.parquet` сабмиты в архив не включены и при необходимости побитно воспроизводятся скриптом `code/reproduce_flagship.py`.

## Финальные варианты, воспроизводимые из архива
1. **`attempt4` (по умолчанию — последний флагман `08.12`, `Gen45_Pure_PM120_RegimeMMR10`):**
   - Базовый `Power-Mean (q = 1.20)` с температурным масштабированием по длине ленты `LenTemp (beta = 0.30)` и `Mix2` в слоте `S20v2` (`Gen3_CLEAN_s20_3seed` + `Gen45_s20`);
   - Режимное смешивание для длинных лент (`L > 60`): `25%` `N67v2_bc63 (T = 1.35)` в слоте `Gen2_S19` и `25%` `50/50 (V4v3_ValFT_4seed T = 0.50 + V6_ValFT_2seed T = 0.60)` в слоте `V4ep1`;
   - Лёгкая категорийная диверсификация `MMR topk20 (lambda = 0.010)` в `float64` (0 совпадений score внутри лент).
   - **5-фолдовая Val (user-disjoint):** `M_len = 0.398156`, `A_disjoint = 0.404985`, `Oracle_B = 0.404587`, `D2xB = 0.402761`, `LU50 = 0.354211`, `short20 = 0.608749`, `unseen = 0.407068`.
   - **Ожидаемый SHA-256 при сборке с `sample_submission.parquet`:** `b20247d54118f91331393cc4bba81ea61d964123c1dad6822b5a6a6464736593`.

2. **`attempt3` (подтверждённый Public LB `0.399470984`, `Gen45_Pure_PM120_Mix2S20`):**
   - Чистый `Power-Mean (q = 1.20)` + `LenTemp (beta = 0.30)` + `Mix2` в слоте `S20v2` (`5/5` фолдов в плюсе, 0 степеней свободы поверх `Stage-2`).
   - **5-фолдовая Val (user-disjoint):** `M_len = 0.398004`, `A_disjoint = 0.404837`, `Oracle_B = 0.404467`, `D2xB = 0.402675`, `LU50 = 0.354069`, `short20 = 0.608717`, `unseen = 0.406806`.
   - **Подтверждённый Public LB:** `0.399470984`.
   - **Ожидаемый SHA-256 при сборке с `sample_submission.parquet`:** `6f828536d83c16de1f4b7a8cae2289c9439ffbcd548642ce6b19e6db20fd6f36`.

## Архитектура ансамбля (4 уровня, `0%` внешних пакетов)
- **Stage-1 (нейросетевые ранжировщики на 3.15 млн лент train, 0 меток Val):** `M1-v3`, `M2-CF-v3`, `V4-v3`, `V6-ColBERT-TWIN` (`code/stage1/`).
- **Stage-2 (5-фолдовый user-disjoint OOF + FullRefit без дрейфующих признаков):**
  - `models/orth7_sealed/` — опорный 7-слотовый банк (`N67 0.27`, `Gen2_S19 0.30`, `S21 0.11`, `S23v2 0.09`, `S20v2 0.08`, `ValFT3 0.12`, `V4ep1 0.03`);
  - `models/Gen3_CLEAN_s21/` — `s21_titan_allsight.py`;
  - `models/Gen3_CLEAN_s23_k48/` — `s23_topk_pairwise_reranker.py` (`Top-48`);
  - `models/Gen3_CLEAN_s20_3seed/` и `models/Gen45_s20/` — `s20_looped_mhc_moe_ranker.py`;
  - `models/N67v2_bc63/` — `n67_v2_res07_cpu.py` (`CatBoost QuerySoftMax RES07`).
- **Val-FT (5-фолдовое user-disjoint дообучение Stage-1 на Val с пофолдовой Z-нормализацией):**
  - `models/M2CFv3_ValFT_3seed/`, `models/M1v3_ValFT_2seed/`, `models/V4v3_ValFT_4seed/`, `models/V6_ValFT_2seed/`.
- **Level-3 (`code/reproduce_flagship.py`, `code/level3/`):**
  - Агрегация `Power-Mean (q = 1.20)` + `LenTemp (beta = 0.30)` + режимные слоты `L > 60` + `MMR topk20 (lambda = 0.010)`.

## Команды воспроизведения (из корня распакованного архива)
```bash
# Последний флагман (Attempt #4 — Gen45_Pure_PM120_RegimeMMR10)
python code/reproduce_flagship.py --variant attempt4 --export-parquet out_attempt4.parquet --sample-submission path/to/sample_submission.parquet

# Подтверждённый Public LB 0.399470984 (Attempt #3 — Gen45_Pure_PM120_Mix2S20)
python code/reproduce_flagship.py --variant attempt3 --export-parquet out_attempt3.parquet --sample-submission path/to/sample_submission.parquet
```
