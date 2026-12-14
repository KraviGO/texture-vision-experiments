# Результаты устойчивости R1–R6

Сгенерировано `sections/03_training/scripts/make_robust_report.py` из `runs/r_robust/metrics.jsonl` (230 запусков). Рецепты: frozen / tuned (LoRA для DINOv2-S, полное дообучение для EfficientNet-B0) × голова mean / cov-d24-nln, + фотометрическая аугментация. R4 и R3 — val; R1/R2/R5 — диагностические shift-тесты. Один seed; разброс между инициализациями не измерялся. Небольшие различия следует читать как описательные.

## R4. Тестовые искажения (val; 7 протоколов, среднее по датасетам)

`clean` — accuracy без искажений, `mca` — средняя по 12 искажениям, `rel_drop_%` — относительное падение.

| backbone | recipe | clean | mca | rel_drop_% |
|---|---|---|---|---|
| dinov2_s14 | fz_mean | 0.852 | 0.778 | 8.705 |
| dinov2_s14 | fz_cov | 0.864 | 0.804 | 7.023 |
| dinov2_s14 | tn_mean | 0.867 | 0.799 | 7.880 |
| dinov2_s14 | tn_cov | 0.883 | 0.806 | 8.706 |
| dinov2_s14 | tn_cov_photo | 0.878 | 0.812 | 7.531 |
| efficientnet_b0 | fz_mean | 0.743 | 0.649 | 12.667 |
| efficientnet_b0 | fz_cov | 0.769 | 0.676 | 12.092 |
| efficientnet_b0 | tn_mean | 0.791 | 0.612 | 22.738 |
| efficientnet_b0 | tn_cov | 0.784 | 0.611 | 22.054 |
| efficientnet_b0 | tn_cov_photo | 0.798 | 0.665 | 16.721 |

Падение accuracy по искажениям, п.п. (clean − искажённая), среднее по датасетам:

| backbone | recipe | bright_dn | bright_up | contrast_dn | contrast_up | gamma_dn | gamma_up | colorshift | blur | noise | rot30 | zoom1.5 | down0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | fz_mean | 0.9 | 2.8 | 1.5 | 3.0 | 2.8 | 2.4 | 2.4 | 15.3 | 22.9 | 11.7 | 9.7 | 13.6 |
| dinov2_s14 | fz_cov | -0.2 | 2.4 | 1.1 | 2.4 | 1.6 | 0.8 | 1.4 | 14.0 | 19.8 | 10.5 | 7.1 | 12.0 |
| dinov2_s14 | tn_mean | 0.8 | 3.3 | 2.4 | 2.5 | 2.0 | 1.3 | 1.8 | 14.8 | 24.2 | 10.1 | 6.3 | 12.6 |
| dinov2_s14 | tn_cov | 1.2 | 3.9 | 2.2 | 3.4 | 2.9 | 2.3 | 1.3 | 16.4 | 23.4 | 11.4 | 10.1 | 13.8 |
| dinov2_s14 | tn_cov_photo | -0.1 | 2.1 | 0.3 | 1.1 | 0.6 | -0.0 | 1.4 | 16.5 | 22.7 | 10.4 | 10.3 | 14.1 |
| efficientnet_b0 | fz_mean | 2.8 | 2.4 | 7.5 | 2.7 | 2.2 | 2.3 | 3.7 | 27.2 | 26.7 | 9.7 | 11.1 | 14.7 |
| efficientnet_b0 | fz_cov | 3.6 | 3.5 | 6.7 | 2.8 | 3.4 | 1.7 | 2.2 | 26.1 | 23.0 | 9.3 | 13.3 | 16.0 |
| efficientnet_b0 | tn_mean | 8.7 | 10.3 | 15.9 | 5.6 | 4.7 | 4.4 | 4.7 | 43.8 | 54.1 | 9.9 | 23.5 | 30.3 |
| efficientnet_b0 | tn_cov | 7.8 | 10.6 | 15.5 | 5.7 | 3.5 | 4.5 | 4.2 | 41.2 | 55.4 | 10.4 | 19.7 | 28.9 |
| efficientnet_b0 | tn_cov_photo | 0.7 | 3.7 | 1.5 | 1.4 | 2.4 | 0.8 | 2.5 | 37.1 | 54.4 | 8.3 | 20.6 | 26.6 |

Mean corruption accuracy по датасетам:

| backbone | recipe | DTD | FMD | KTH-TIPS2-b | Leather | mean |
|---|---|---|---|---|---|---|
| dinov2_s14 | fz_cov | 0.755 | 0.898 | 0.850 | 0.712 | 0.804 |
| dinov2_s14 | fz_mean | 0.732 | 0.860 | 0.833 | 0.688 | 0.778 |
| dinov2_s14 | tn_cov | 0.758 | 0.890 | 0.830 | 0.746 | 0.806 |
| dinov2_s14 | tn_cov_photo | 0.757 | 0.898 | 0.844 | 0.749 | 0.812 |
| dinov2_s14 | tn_mean | 0.742 | 0.861 | 0.837 | 0.756 | 0.799 |
| efficientnet_b0 | fz_cov | 0.601 | 0.715 | 0.770 | 0.618 | 0.676 |
| efficientnet_b0 | fz_mean | 0.594 | 0.680 | 0.734 | 0.589 | 0.649 |
| efficientnet_b0 | tn_cov | 0.547 | 0.635 | 0.626 | 0.637 | 0.611 |
| efficientnet_b0 | tn_cov_photo | 0.576 | 0.687 | 0.743 | 0.655 | 0.665 |
| efficientnet_b0 | tn_mean | 0.542 | 0.655 | 0.610 | 0.639 | 0.612 |

## R3. Новый физический образец (KTH-TIPS2-b, val ротационных фолдов f0–f3: образец не виден в обучении)

| backbone | recipe | val_acc |
|---|---|---|
| dinov2_s14 | fz_mean | 0.860 |
| efficientnet_b0 | fz_mean | 0.816 |
| efficientnet_b0 | fz_cov | 0.831 |
| dinov2_s14 | fz_cov | 0.879 |
| dinov2_s14 | tn_mean | 0.862 |
| efficientnet_b0 | tn_mean | 0.817 |
| efficientnet_b0 | tn_cov | 0.823 |
| dinov2_s14 | tn_cov | 0.865 |
| dinov2_s14 | tn_cov_photo | 0.873 |
| efficientnet_b0 | tn_cov_photo | 0.844 |

## R6. Перенос KTH-TIPS2-b → KTH-TIPS (6 общих классов; все изображения KTH-TIPS как тест)

`val_acc` — in-domain (11 классов, новый образец), `xdomain_acc` — KTH-TIPS (6 классов, другая съёмка/разрешение); числа не строго сопоставимы (разное число классов).

| backbone | recipe | val_acc | xdomain_acc | drop_pp |
|---|---|---|---|---|
| dinov2_s14 | fz_mean | 0.860 | 0.910 | -4.950 |
| efficientnet_b0 | fz_mean | 0.816 | 0.824 | -0.748 |
| efficientnet_b0 | fz_cov | 0.831 | 0.852 | -2.104 |
| dinov2_s14 | fz_cov | 0.879 | 0.922 | -4.281 |
| dinov2_s14 | tn_mean | 0.862 | 0.914 | -5.142 |
| efficientnet_b0 | tn_mean | 0.817 | 0.864 | -4.686 |
| efficientnet_b0 | tn_cov | 0.823 | 0.860 | -3.685 |
| dinov2_s14 | tn_cov | 0.865 | 0.915 | -5.001 |
| dinov2_s14 | tn_cov_photo | 0.873 | 0.924 | -5.128 |
| efficientnet_b0 | tn_cov_photo | 0.844 | 0.859 | -1.520 |

## R1. Сдвиг масштаба (KTH-TIPS2-b)

`scl_up`: обучение на масштабах 2–4, тест 7–10; `scl_dn` — наоборот. `test_id_acc` — тот же диапазон масштабов, новый образец; `test_acc` — сдвинутый.

| backbone | recipe | scl_dn:test_id_acc | scl_up:test_id_acc | scl_dn:test_acc | scl_up:test_acc | scl_dn:drop_pp | scl_up:drop_pp | scl_dn:n | scl_up:n |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | fz_mean | 0.840 | 0.860 | 0.818 | 0.780 | 2.225 | 7.955 | 4 | 4 |
| efficientnet_b0 | fz_mean | 0.790 | 0.798 | 0.682 | 0.713 | 10.795 | 8.491 | 4 | 4 |
| efficientnet_b0 | fz_cov | 0.796 | 0.809 | 0.696 | 0.717 | 9.959 | 9.201 | 4 | 4 |
| dinov2_s14 | fz_cov | 0.864 | 0.881 | 0.837 | 0.811 | 2.699 | 7.023 | 4 | 4 |
| dinov2_s14 | tn_mean | 0.848 | 0.866 | 0.842 | 0.793 | 0.537 | 7.355 | 4 | 4 |
| efficientnet_b0 | tn_mean | 0.778 | 0.792 | 0.718 | 0.670 | 5.950 | 12.216 | 4 | 4 |
| efficientnet_b0 | tn_cov | 0.785 | 0.795 | 0.711 | 0.691 | 7.371 | 10.401 | 4 | 4 |
| dinov2_s14 | tn_cov | 0.855 | 0.873 | 0.847 | 0.804 | 0.789 | 6.913 | 4 | 4 |
| dinov2_s14 | tn_cov_photo | 0.878 | 0.903 | 0.806 | 0.806 | 7.276 | 9.754 | 4 | 4 |
| efficientnet_b0 | tn_cov_photo | 0.807 | 0.818 | 0.695 | 0.699 | 11.174 | 11.884 | 4 | 4 |

## R2. Сдвиг позы/освещения (KTH-TIPS2-b)

`pose{g}`: обучение на двух группах поз/освещения, тест на третьей (с новым образцом).

| backbone | recipe | pose0:test_id_acc | pose1:test_id_acc | pose2:test_id_acc | pose0:test_acc | pose1:test_acc | pose2:test_acc | pose0:drop_pp | pose1:drop_pp | pose2:drop_pp | pose0:n | pose1:n | pose2:n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | fz_mean | 0.917 | 0.896 | 0.905 | 0.903 | 0.883 | 0.903 | 1.389 | 1.389 | 0.253 | 2 | 2 | 2 |
| efficientnet_b0 | fz_mean | 0.891 | 0.850 | 0.855 | 0.875 | 0.842 | 0.860 | 1.578 | 0.758 | -0.505 | 2 | 2 | 2 |
| efficientnet_b0 | fz_cov | 0.902 | 0.870 | 0.881 | 0.886 | 0.870 | 0.881 | 1.578 | 0.000 | -0.063 | 2 | 2 | 2 |
| dinov2_s14 | fz_cov | 0.939 | 0.917 | 0.925 | 0.928 | 0.907 | 0.915 | 1.073 | 1.010 | 0.947 | 2 | 2 | 2 |
| dinov2_s14 | tn_mean | 0.929 | 0.903 | 0.916 | 0.926 | 0.895 | 0.910 | 0.316 | 0.821 | 0.568 | 2 | 2 | 2 |
| efficientnet_b0 | tn_mean | 0.890 | 0.855 | 0.852 | 0.872 | 0.843 | 0.861 | 1.705 | 1.199 | -0.884 | 2 | 2 | 2 |
| efficientnet_b0 | tn_cov | 0.899 | 0.861 | 0.874 | 0.884 | 0.855 | 0.876 | 1.515 | 0.631 | -0.189 | 2 | 2 | 2 |
| dinov2_s14 | tn_cov | 0.931 | 0.920 | 0.917 | 0.924 | 0.915 | 0.900 | 0.694 | 0.505 | 1.641 | 2 | 2 | 2 |
| dinov2_s14 | tn_cov_photo | 0.926 | 0.904 | 0.912 | 0.909 | 0.908 | 0.912 | 1.641 | -0.379 | 0.063 | 2 | 2 | 2 |
| efficientnet_b0 | tn_cov_photo | 0.910 | 0.893 | 0.893 | 0.905 | 0.886 | 0.902 | 0.442 | 0.694 | -0.884 | 2 | 2 | 2 |

## R5. Shortcut Leather: тёмные → светлые файлы

Обучение на самых тёмных 50 % файлов каждого класса, `test_acc` — на самых светлых 30 %; `rgb` против `gray_norm`.

| backbone | recipe | gray_norm:test_id_acc | rgb:test_id_acc | gray_norm:test_acc | rgb:test_acc | gray_norm:drop_pp | rgb:drop_pp |
|---|---|---|---|---|---|---|---|
| dinov2_s14 | fz_mean | 0.486 | 0.603 | 0.389 | 0.297 | 9.696 | 30.620 |
| efficientnet_b0 | fz_mean | 0.406 | 0.471 | 0.334 | 0.285 | 7.157 | 18.618 |
| efficientnet_b0 | fz_cov | 0.437 | 0.526 | 0.408 | 0.291 | 2.883 | 23.476 |
| dinov2_s14 | fz_cov | 0.500 | 0.560 | 0.394 | 0.311 | 10.636 | 24.867 |
| dinov2_s14 | tn_mean | 0.514 | 0.509 | 0.357 | 0.250 | 15.732 | 25.837 |
| efficientnet_b0 | tn_mean | 0.534 | 0.483 | 0.400 | 0.227 | 13.412 | 25.629 |
| efficientnet_b0 | tn_cov | 0.517 | 0.497 | 0.398 | 0.248 | 11.942 | 24.938 |
| dinov2_s14 | tn_cov | 0.551 | 0.537 | 0.435 | 0.249 | 11.622 | 28.775 |
| dinov2_s14 | tn_cov_photo | 0.534 | 0.549 | 0.399 | 0.311 | 13.575 | 23.724 |
| efficientnet_b0 | tn_cov_photo | 0.531 | 0.511 | 0.419 | 0.262 | 11.252 | 24.981 |

## Что каждый фактор меняет в устойчивости (R4, п.п.)

`d_drop_pp` < 0 — фактор уменьшает падение под искажениями сверх изменения чистой точности (т.е. даёт настоящую устойчивость, а не просто более высокий уровень).

| backbone | фактор | d_clean_pp | d_mca_pp | d_drop_pp |
|---|---|---|---|---|
| dinov2_s14 | настройка бэкбона (frozen → tuned), mean | 0.920 | 1.360 | -0.440 |
| dinov2_s14 | cov вместо mean, frozen | 1.470 | 2.180 | -0.700 |
| dinov2_s14 | cov вместо mean, tuned | 1.030 | 0.100 | 0.920 |
| dinov2_s14 | + фотометрика (tuned cov) | 0.050 | 0.930 | -0.880 |
| efficientnet_b0 | настройка бэкбона (frozen → tuned), mean | 2.800 | -7.490 | 10.290 |
| efficientnet_b0 | cov вместо mean, frozen | 2.090 | 3.050 | -0.970 |
| efficientnet_b0 | cov вместо mean, tuned | -0.170 | 0.640 | -0.810 |
| efficientnet_b0 | + фотометрика (tuned cov) | 1.710 | 8.090 | -6.380 |

