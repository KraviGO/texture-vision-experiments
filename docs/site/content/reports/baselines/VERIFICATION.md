# Проверка проекта (`sections/02_baselines/scripts/verify_project.py`)

Исторический прогон: 2026-10-27 14:21. Итог: **41 пройдено, 0 предупреждений, 0 ошибок**.

| раздел | результат | проверка | замечание |
|---|---|---|---|
| A data | PASS | all manifest files exist | 0 missing, e.g. [] |
| A data | PASS | paths unique |  |
| A data | PASS | DTD: no group and no identical file in several splits | groups 0, md5 0 |
| A data | PASS | DTD: every class present in train/val/test |  |
| A data | PASS | KTH-TIPS2-b: no group and no identical file in several splits | groups 0, md5 0 |
| A data | PASS | KTH-TIPS2-b: every class present in train/val/test |  |
| A data | PASS | KTH-TIPS2-b: no group in several folds | 0 groups |
| A data | PASS | KTH-TIPS2-b: every class in every fold |  |
| A data | PASS | Kylberg: no group and no identical file in several splits | groups 0, md5 0 |
| A data | PASS | Kylberg: every class present in train/val/test |  |
| A data | PASS | Kylberg: no group in several folds | 0 groups |
| A data | PASS | Kylberg: every class in every fold |  |
| A data | PASS | Leather: no group and no identical file in several splits | groups 0, md5 0 |
| A data | PASS | Leather: every class present in train/val/test |  |
| A data | PASS | Leather: no group in several folds | 0 groups |
| A data | PASS | Leather: every class in every fold |  |
| A data | PASS | Kylberg/KTH folds are the letters a-d (4 folds, 28/11 groups each) |  |
| A data | PASS | Leather: 5 folds of equal size |  |
| A data | PASS | KTH-TIPS2-b: 44 physical samples x 108 frames |  |
| B predictions | PASS | hand: 84 configurations each cover exactly the right rows | [] |
| B predictions | PASS | hand: per-fold accuracy recomputed from predictions equals the results table (156 folds) | max diff 0.00e+00 |
| B predictions | PASS | frozen: 228 configurations each cover exactly the right rows | [] |
| B predictions | PASS | frozen: per-fold accuracy recomputed from predictions equals the results table (462 folds) | max diff 0.00e+00 |
| B predictions | PASS | finetune: 21 configurations each cover exactly the right rows | [] |
| B predictions | PASS | finetune: per-fold accuracy recomputed from predictions equals the results table (66 folds) | max diff 0.00e+00 |
| C intervals | PASS | point estimate lies inside its 95% CI (accuracy and macro-F1) |  |
| C intervals | PASS | CI widths are positive except at the 100% ceiling |  |
| C intervals | PASS | interval width grows with fewer independent groups (KTH 44 groups wider than Leather 3027) |  |
| C intervals | PASS | paired differences: point estimate inside its CI (tolerance 0.5 p.p.) |  |
| C intervals | PASS | paired difference equals the difference of the point estimates |  |
| D determinism | PASS | recomputed linear probe (resnet18 / KTH / fold 0) equals the stored result | 0.917508 vs 0.917508 |
| D determinism | PASS | two independent implementations of the ResNet-50 probe agree (18 configs) |  |
| E claims | PASS | Kylberg is brightness-normalised (std of image mean < 0.2) |  |
| E claims | PASS | DTD: 82 files excluded (9 exact + 73 near-copies) |  |
| E claims | PASS | Leather: 3054 unique md5 and 3027 near-copy clusters |  |
| E claims | PASS | naive random CV inflates KTH by >10 p.p. and Kylberg by <2 p.p. |  |
| E claims | PASS | KTH embedding: physical sample explains more variance than class |  |
| E claims | PASS | Leather scores high while colour alone separates it (colour RF 0.97 in reports/data_audit/shortcut) |  |
| F misc | PASS | executed notebook 01_eda_textures.executed.ipynb has no error outputs (32 cells) | cells [] |
| F misc | PASS | pretrained weights match size and SHA-256 | ok       resnet18-f37072fd.pth; ok       resnet50-11ad3fa6.pth; ok       mobilenet_v3_large-8738ca79.pth; ok       efficientnet_b0_rwightman-7f5810bc.pth; ok    |
| F misc | PASS | BASELINE_REPORT.md is newer than the comparison tables | re-run sections/02_baselines/scripts/make_baseline_report.py |
