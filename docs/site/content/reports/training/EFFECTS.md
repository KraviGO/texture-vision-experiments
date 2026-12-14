# Почему варианты различаются: парный анализ по изображениям (val)

Сгенерировано `sections/03_training/scripts/analyze_effects.py`. Обе модели в паре классифицируют **одни и те же** val-изображения; `b` — A ошибся, B угадал, `c` — наоборот; `p` — точный тест Мак-Немара (обычно приблизительный: изображения из разных протоколов частично пересекаются, а single seed не учитывает разброс обучения, поэтому p<0.05 — необходимое, но не достаточное условие). `prot+` — число протоколов, где B лучше A. Test не используется.

## C1. cov-d24-nln против mean (дообученные модели, без аугментаций; E5)

A = mean, B = cov-d24-nln.

| backbone | dataset | n_prot | n_img | accA | accB | delta_pp | b | c | prot_plus | p |
|---|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 1 | 1838 | 0.771 | 0.784 | 1.306 | 91 | 67 | 1 | 0.067 |
| dinov2_s14 | FMD | 1 | 100 | 0.880 | 0.930 | 5.000 | 6 | 1 | 1 | 0.125 |
| dinov2_s14 | KTH-TIPS2-b | 2 | 2376 | 0.815 | 0.821 | 0.547 | 38 | 25 | 1 | 0.130 |
| dinov2_s14 | Leather | 1 | 720 | 0.960 | 0.964 | 0.417 | 10 | 7 | 1 | 0.629 |
| efficientnet_b0 | DTD | 1 | 1838 | 0.646 | 0.643 | -0.326 | 120 | 126 | 0 | 0.750 |
| efficientnet_b0 | FMD | 1 | 100 | 0.780 | 0.760 | -2.000 | 6 | 8 | 0 | 0.790 |
| efficientnet_b0 | KTH-TIPS2-b | 2 | 2376 | 0.786 | 0.782 | -0.337 | 23 | 31 | 1 | 0.341 |
| efficientnet_b0 | Leather | 1 | 720 | 0.922 | 0.910 | -1.250 | 17 | 26 | 0 | 0.222 |

По классам: `rho_gain_vs_baseline` < 0 — прирост достаётся слабым классам (возможна регрессия к среднему); `rho_log_lap/aniso/entropy` — связь прироста со свойством класса.

| backbone | dataset | n_cls | mean_gain_pp | classes_better | classes_worse | rho_gain_vs_baseline | rho_log_lap | rho_aniso | rho_entropy |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 47 | 1.360 | 22 | 11 | -0.350 | -0.070 | -0.030 | -0.150 |
| dinov2_s14 | FMD | 10 | 5.000 | 5 | 1 | -0.560 |  |  |  |
| dinov2_s14 | KTH-TIPS2-b | 11 | 0.550 | 3 | 2 | -0.420 | 0.350 | -0.060 | 0.190 |
| efficientnet_b0 | DTD | 47 | -0.230 | 16 | 19 | -0.340 | -0.050 | 0.110 | -0.280 |
| efficientnet_b0 | FMD | 10 | -2.000 | 4 | 5 | -0.220 |  |  |  |
| efficientnet_b0 | KTH-TIPS2-b | 11 | -0.340 | 2 | 4 | 0.440 | -0.280 | -0.240 | -0.240 |

## C2. Аугментация `photo` против `none` (обе головы вместе; E5)

| backbone | dataset | n_img | accA | accB | delta_pp | b | c | p |
|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 3676 | 0.777 | 0.775 | -0.272 | 124 | 134 | 0.575 |
| dinov2_s14 | FMD | 200 | 0.905 | 0.900 | -0.500 | 3 | 4 | 1.000 |
| dinov2_s14 | KTH-TIPS2-b | 4752 | 0.818 | 0.846 | 2.799 | 258 | 125 | 0.0e+00 |
| dinov2_s14 | Leather | 1440 | 0.962 | 0.951 | -1.042 | 17 | 32 | 0.044 |
| efficientnet_b0 | DTD | 3676 | 0.645 | 0.644 | -0.082 | 206 | 209 | 0.922 |
| efficientnet_b0 | FMD | 200 | 0.770 | 0.780 | 1.000 | 12 | 10 | 0.832 |
| efficientnet_b0 | KTH-TIPS2-b | 4752 | 0.784 | 0.796 | 1.179 | 146 | 90 | 3.0e-04 |
| efficientnet_b0 | Leather | 1440 | 0.916 | 0.907 | -0.903 | 31 | 44 | 0.165 |

## C2. Аугментация `scale` против `none` (обе головы вместе; E5)

| backbone | dataset | n_img | accA | accB | delta_pp | b | c | p |
|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 3676 | 0.777 | 0.774 | -0.381 | 127 | 141 | 0.427 |
| dinov2_s14 | FMD | 200 | 0.905 | 0.890 | -1.500 | 1 | 4 | 0.375 |
| dinov2_s14 | KTH-TIPS2-b | 4752 | 0.818 | 0.817 | -0.105 | 48 | 53 | 0.691 |
| dinov2_s14 | Leather | 1440 | 0.962 | 0.916 | -4.583 | 20 | 86 | 0.0e+00 |
| efficientnet_b0 | DTD | 3676 | 0.645 | 0.630 | -1.496 | 165 | 220 | 0.006 |
| efficientnet_b0 | FMD | 200 | 0.770 | 0.750 | -2.000 | 7 | 11 | 0.481 |
| efficientnet_b0 | KTH-TIPS2-b | 4752 | 0.784 | 0.776 | -0.821 | 48 | 87 | 0.001 |
| efficientnet_b0 | Leather | 1440 | 0.916 | 0.854 | -6.181 | 55 | 144 | 0.0e+00 |

## C2. Аугментация `both` против `none` (обе головы вместе; E5)

| backbone | dataset | n_img | accA | accB | delta_pp | b | c | p |
|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 3676 | 0.777 | 0.773 | -0.408 | 142 | 157 | 0.418 |
| dinov2_s14 | FMD | 200 | 0.905 | 0.910 | 0.500 | 4 | 3 | 1.000 |
| dinov2_s14 | KTH-TIPS2-b | 4752 | 0.818 | 0.853 | 3.535 | 266 | 98 | 0.0e+00 |
| dinov2_s14 | Leather | 1440 | 0.962 | 0.910 | -5.208 | 21 | 96 | 0.0e+00 |
| efficientnet_b0 | DTD | 3676 | 0.645 | 0.641 | -0.354 | 248 | 261 | 0.595 |
| efficientnet_b0 | FMD | 200 | 0.770 | 0.805 | 3.500 | 12 | 5 | 0.143 |
| efficientnet_b0 | KTH-TIPS2-b | 4752 | 0.784 | 0.798 | 1.410 | 156 | 89 | 0.0e+00 |
| efficientnet_b0 | Leather | 1440 | 0.916 | 0.875 | -4.097 | 50 | 109 | 0.0e+00 |

## C3. Дообучение (LoRA / FT) против замороженного бэкбона, голова mean (E1 против E5)

| backbone | dataset | n_prot | n_img | accA | accB | delta_pp | b | c | prot_plus | p |
|---|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 1 | 1838 | 0.756 | 0.771 | 1.523 | 95 | 67 | 1 | 0.034 |
| dinov2_s14 | FMD | 1 | 100 | 0.910 | 0.880 | -3.000 | 2 | 5 | 0 | 0.453 |
| dinov2_s14 | KTH-TIPS2-b | 2 | 2376 | 0.825 | 0.815 | -1.010 | 42 | 66 | 1 | 0.026 |
| dinov2_s14 | Leather | 1 | 720 | 0.869 | 0.960 | 9.028 | 72 | 7 | 1 | 0.0e+00 |
| efficientnet_b0 | DTD | 1 | 1838 | 0.650 | 0.646 | -0.326 | 157 | 163 | 0 | 0.780 |
| efficientnet_b0 | FMD | 1 | 100 | 0.750 | 0.780 | 3.000 | 7 | 4 | 1 | 0.549 |
| efficientnet_b0 | KTH-TIPS2-b | 2 | 2376 | 0.772 | 0.786 | 1.389 | 94 | 61 | 2 | 0.010 |
| efficientnet_b0 | Leather | 1 | 720 | 0.781 | 0.922 | 14.167 | 119 | 17 | 1 | 0.0e+00 |

| backbone | dataset | n_cls | mean_gain_pp | classes_better | classes_worse | rho_gain_vs_baseline | rho_log_lap | rho_aniso | rho_entropy |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 47 | 1.500 | 22 | 12 | -0.130 | 0.040 | -0.060 | 0.240 |
| dinov2_s14 | FMD | 10 | -3.000 | 1 | 3 | -0.210 |  |  |  |
| dinov2_s14 | KTH-TIPS2-b | 11 | -1.010 | 4 | 3 | 0.290 | 0.120 | -0.740 | 0.340 |
| efficientnet_b0 | DTD | 47 | -0.370 | 22 | 16 | -0.140 | -0.100 | -0.050 | -0.040 |
| efficientnet_b0 | FMD | 10 | 3.000 | 4 | 1 | -0.850 |  |  |  |
| efficientnet_b0 | KTH-TIPS2-b | 11 | 1.390 | 7 | 3 | -0.540 | -0.460 | 0.020 | -0.650 |

## C4. cov против mean на замороженном бэкбоне (E1; cov — голова d48 по умолчанию)

| backbone | dataset | n_prot | n_img | accA | accB | delta_pp | b | c | prot_plus | p |
|---|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 1 | 1838 | 0.756 | 0.656 | -10.011 | 64 | 248 | 0 | 0.0e+00 |
| dinov2_s14 | FMD | 2 | 200 | 0.875 | 0.820 | -5.500 | 8 | 19 | 0 | 0.052 |
| dinov2_s14 | GTOS-Mobile | 1 | 13338 | 0.880 | 0.820 | -5.998 | 264 | 1064 | 0 | 0.0e+00 |
| dinov2_s14 | KTH-TIPS2-b | 2 | 2376 | 0.825 | 0.798 | -2.694 | 20 | 84 | 0 | 0.0e+00 |
| dinov2_s14 | Leather | 2 | 1440 | 0.878 | 0.901 | 2.361 | 80 | 46 | 2 | 0.003 |
| dinov2_s14 | MINC-2500 | 1 | 2875 | 0.725 | 0.764 | 3.896 | 333 | 221 | 1 | 0.0e+00 |
| efficientnet_b0 | DTD | 1 | 1838 | 0.650 | 0.608 | -4.135 | 132 | 208 | 0 | 0.0e+00 |
| efficientnet_b0 | FMD | 2 | 200 | 0.785 | 0.705 | -8.000 | 11 | 27 | 0 | 0.014 |
| efficientnet_b0 | GTOS-Mobile | 1 | 13338 | 0.806 | 0.822 | 1.597 | 754 | 541 | 1 | 0.0e+00 |
| efficientnet_b0 | KTH-TIPS2-b | 2 | 2376 | 0.772 | 0.782 | 1.052 | 91 | 66 | 1 | 0.055 |
| efficientnet_b0 | Leather | 2 | 1440 | 0.782 | 0.854 | 7.222 | 172 | 68 | 2 | 0.0e+00 |
| efficientnet_b0 | MINC-2500 | 1 | 2875 | 0.632 | 0.623 | -0.904 | 288 | 314 | 0 | 0.308 |

| backbone | dataset | n_cls | mean_gain_pp | classes_better | classes_worse | rho_gain_vs_baseline | rho_log_lap | rho_aniso | rho_entropy |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_s14 | DTD | 47 | -10.090 | 1 | 42 | 0.010 | -0.020 | 0.040 | 0.190 |
| dinov2_s14 | FMD | 10 | -5.500 | 2 | 7 | 0.090 |  |  |  |
| dinov2_s14 | GTOS-Mobile | 20 | -3.910 | 1 | 16 | 0.530 |  |  |  |
| dinov2_s14 | KTH-TIPS2-b | 11 | -2.690 | 1 | 4 | 0.470 | 0.090 | -0.080 | 0.380 |
| dinov2_s14 | MINC-2500 | 23 | 3.900 | 16 | 5 | -0.350 |  |  |  |
| efficientnet_b0 | DTD | 47 | -4.080 | 10 | 31 | -0.150 | -0.170 | 0.090 | -0.180 |
| efficientnet_b0 | FMD | 10 | -8.000 | 2 | 7 | -0.280 |  |  |  |
| efficientnet_b0 | GTOS-Mobile | 20 | 1.330 | 11 | 6 | -0.330 |  |  |  |
| efficientnet_b0 | KTH-TIPS2-b | 11 | 1.050 | 6 | 4 | -0.030 | -0.350 | -0.420 | -0.270 |
| efficientnet_b0 | MINC-2500 | 23 | -0.900 | 9 | 11 | -0.610 |  |  |  |

## Самые выигравшие и проигравшие классы

A → B, п.п. по классам (val, пул протоколов).

**C1 · Leather · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| non_defective | 0.967 | 0.958 | -0.833 |
| growth_marks | 1.000 | 1.000 | 0.000 |
| pinhole | 0.967 | 0.967 | 0.000 |
| folding_marks | 0.950 | 0.958 | 0.833 |
| loose_grains | 0.983 | 0.992 | 0.833 |
| grain_off | 0.892 | 0.908 | 1.667 |

**C1 · Leather · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| folding_marks | 0.900 | 0.858 | -4.167 |
| grain_off | 0.867 | 0.842 | -2.500 |
| loose_grains | 0.958 | 0.942 | -1.667 |
| non_defective | 0.917 | 0.917 | 0.000 |
| pinhole | 0.900 | 0.900 | 0.000 |
| growth_marks | 0.992 | 1.000 | 0.833 |

**C1 · KTH-TIPS2-b · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| corduroy | 0.273 | 0.213 | -6.019 |
| cracker | 1.000 | 0.995 | -0.463 |
| cork | 1.000 | 1.000 | 0.000 |
| brown_bread | 0.963 | 0.981 | 1.852 |
| wool | 0.505 | 0.532 | 2.778 |
| cotton | 0.227 | 0.306 | 7.870 |

**C1 · KTH-TIPS2-b · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| corduroy | 0.227 | 0.190 | -3.704 |
| cracker | 0.597 | 0.579 | -1.852 |
| wool | 0.500 | 0.495 | -0.463 |
| white_bread | 1.000 | 1.000 | 0.000 |
| brown_bread | 0.903 | 0.912 | 0.926 |
| wood | 0.981 | 1.000 | 1.852 |

**C1 · FMD · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| stone | 0.900 | 0.800 | -10.000 |
| fabric | 1.000 | 1.000 | 0.000 |
| leather | 1.000 | 1.000 | 0.000 |
| metal | 0.800 | 0.900 | 10.000 |
| water | 0.900 | 1.000 | 10.000 |
| plastic | 0.600 | 0.800 | 20.000 |

**C1 · FMD · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| metal | 0.800 | 0.600 | -20.000 |
| wood | 0.700 | 0.500 | -20.000 |
| glass | 0.800 | 0.700 | -10.000 |
| plastic | 0.500 | 0.600 | 10.000 |
| paper | 0.700 | 0.800 | 10.000 |
| stone | 0.700 | 0.900 | 20.000 |

**C3 · Leather · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| loose_grains | 0.933 | 0.983 | 5.000 |
| non_defective | 0.892 | 0.967 | 7.500 |
| folding_marks | 0.858 | 0.950 | 9.167 |
| grain_off | 0.792 | 0.892 | 10.000 |
| pinhole | 0.858 | 0.967 | 10.833 |
| growth_marks | 0.883 | 1.000 | 11.667 |

**C3 · Leather · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| growth_marks | 1.000 | 0.992 | -0.833 |
| non_defective | 0.850 | 0.917 | 6.667 |
| loose_grains | 0.850 | 0.958 | 10.833 |
| folding_marks | 0.775 | 0.900 | 12.500 |
| pinhole | 0.667 | 0.900 | 23.333 |
| grain_off | 0.542 | 0.867 | 32.500 |

**C3 · KTH-TIPS2-b · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| cotton | 0.361 | 0.227 | -13.426 |
| corduroy | 0.319 | 0.273 | -4.630 |
| wool | 0.519 | 0.505 | -1.389 |
| cork | 0.991 | 1.000 | 0.926 |
| cracker | 0.972 | 1.000 | 2.778 |
| brown_bread | 0.921 | 0.963 | 4.167 |

**C3 · KTH-TIPS2-b · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| wool | 0.514 | 0.500 | -1.389 |
| linen | 1.000 | 0.991 | -0.926 |
| aluminium_foil | 1.000 | 0.995 | -0.463 |
| cork | 0.972 | 1.000 | 2.778 |
| cotton | 0.417 | 0.449 | 3.241 |
| corduroy | 0.185 | 0.227 | 4.167 |

**C3 · FMD · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| plastic | 0.800 | 0.600 | -20.000 |
| glass | 1.000 | 0.900 | -10.000 |
| water | 1.000 | 0.900 | -10.000 |
| fabric | 1.000 | 1.000 | 0.000 |
| wood | 0.800 | 0.800 | 0.000 |
| stone | 0.800 | 0.900 | 10.000 |

**C3 · FMD · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| glass | 0.900 | 0.800 | -10.000 |
| fabric | 0.900 | 0.900 | 0.000 |
| foliage | 0.800 | 0.800 | 0.000 |
| paper | 0.600 | 0.700 | 10.000 |
| stone | 0.600 | 0.700 | 10.000 |
| wood | 0.600 | 0.700 | 10.000 |

**C4 · Leather · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| loose_grains | 0.938 | 0.938 | 0.000 |
| non_defective | 0.912 | 0.917 | 0.417 |
| growth_marks | 0.925 | 0.933 | 0.833 |
| folding_marks | 0.871 | 0.888 | 1.667 |
| pinhole | 0.871 | 0.921 | 5.000 |
| grain_off | 0.750 | 0.812 | 6.250 |

**C4 · Leather · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| folding_marks | 0.762 | 0.792 | 2.917 |
| growth_marks | 0.946 | 0.975 | 2.917 |
| loose_grains | 0.862 | 0.896 | 3.333 |
| non_defective | 0.871 | 0.929 | 5.833 |
| grain_off | 0.542 | 0.679 | 13.750 |
| pinhole | 0.708 | 0.854 | 14.583 |

**C4 · KTH-TIPS2-b · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| cotton | 0.361 | 0.176 | -18.519 |
| corduroy | 0.319 | 0.241 | -7.870 |
| brown_bread | 0.921 | 0.870 | -5.093 |
| wool | 0.519 | 0.519 | 0.000 |
| wood | 1.000 | 1.000 | 0.000 |
| cracker | 0.972 | 0.995 | 2.315 |

**C4 · KTH-TIPS2-b · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| corduroy | 0.185 | 0.125 | -6.019 |
| linen | 1.000 | 0.949 | -5.093 |
| wool | 0.514 | 0.505 | -0.926 |
| wood | 0.968 | 0.991 | 2.315 |
| brown_bread | 0.884 | 0.935 | 5.093 |
| cracker | 0.574 | 0.694 | 12.037 |

**C4 · FMD · dinov2_s14**

| cls | A | B | gain_pp |
|---|---|---|---|
| plastic | 0.750 | 0.550 | -20.000 |
| metal | 0.800 | 0.700 | -10.000 |
| fabric | 1.000 | 0.900 | -10.000 |
| glass | 0.900 | 0.900 | 0.000 |
| stone | 0.750 | 0.800 | 5.000 |
| wood | 0.850 | 0.950 | 10.000 |

**C4 · FMD · efficientnet_b0**

| cls | A | B | gain_pp |
|---|---|---|---|
| glass | 0.900 | 0.550 | -35.000 |
| metal | 0.750 | 0.550 | -20.000 |
| wood | 0.750 | 0.600 | -15.000 |
| fabric | 0.850 | 0.850 | 0.000 |
| water | 0.850 | 0.950 | 10.000 |
| stone | 0.600 | 0.750 | 15.000 |

## Где сосредоточены ошибки (дообученная модель, голова mean, без аугментаций; пул val-протоколов)

`top3_share` — доля всех ошибок, приходящаяся на 3 самых трудных класса; затем самые частые пары «истинный → предсказанный».

| backbone | dataset | n_img | err_rate | hardest | top3_share |
|---|---|---|---|---|---|
| dinov2_s14 | DTD | 1838 | 0.229 | blotchy, pitted, grooved | 0.143 |
| dinov2_s14 | FMD | 100 | 0.120 | plastic, metal, wood | 0.667 |
| dinov2_s14 | KTH-TIPS2-b | 2376 | 0.185 | cotton, corduroy, wool | 0.982 |
| dinov2_s14 | Leather | 720 | 0.040 | grain_off, folding_marks, pinhole | 0.793 |
| efficientnet_b0 | DTD | 1838 | 0.354 | pitted, blotchy, smeared | 0.132 |
| efficientnet_b0 | FMD | 100 | 0.220 | plastic, paper, stone | 0.500 |
| efficientnet_b0 | KTH-TIPS2-b | 2376 | 0.214 | corduroy, cotton, wool | 0.774 |
| efficientnet_b0 | Leather | 720 | 0.078 | grain_off, folding_marks, pinhole | 0.714 |

- dinov2_s14 · DTD: dotted → polka-dotted (15); lined → banded (9); porous → pitted (9)
- dinov2_s14 · FMD: plastic → glass (2); glass → water (1); metal → glass (1)
- dinov2_s14 · KTH-TIPS2-b: corduroy → wool (107); cotton → linen (99); cotton → wool (68)
- dinov2_s14 · Leather: folding_marks → grain_off (5); grain_off → folding_marks (5); grain_off → pinhole (3)
- efficientnet_b0 · DTD: dotted → polka-dotted (19); pitted → porous (13); lined → banded (10)
- efficientnet_b0 · FMD: metal → wood (2); plastic → glass (2); stone → wood (2)
- efficientnet_b0 · KTH-TIPS2-b: corduroy → wool (91); cracker → brown_bread (87); wool → cotton (61)
- efficientnet_b0 · Leather: folding_marks → grain_off (6); grain_off → loose_grains (6); non_defective → pinhole (6)

