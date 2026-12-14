# Дообучение: сводка

Запусков выполнено: **72 из 72** (модели: resnet18, mobilenet_v3_large, efficientnet_b0). Веса: `checkpoints/baseline_finetune/`, всего 72 файлов, 1792 МБ.

## Статус по моделям / датасетам / входам

| model | dataset | variant | state | runs_done | runs_total | acc_pooled | mean_fold_acc | weights_files | weights_mb |
|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0 | DTD | gray_norm | complete | 1 | 1 | 0.585 | 0.585 | 1 | 16 |
| efficientnet_b0 | DTD | rgb | complete | 1 | 1 | 0.624 | 0.624 | 1 | 16 |
| efficientnet_b0 | KTH-TIPS2-b | gray_norm | complete | 4 | 4 | 0.782 | 0.782 | 4 | 62 |
| efficientnet_b0 | KTH-TIPS2-b | rgb | complete | 4 | 4 | 0.812 | 0.812 | 4 | 62 |
| efficientnet_b0 | Kylberg | rgb | complete | 4 | 4 | 0.992 | 0.992 | 4 | 63 |
| efficientnet_b0 | Leather | gray_norm | complete | 5 | 5 | 0.781 | 0.781 | 5 | 78 |
| efficientnet_b0 | Leather | rgb | complete | 5 | 5 | 0.912 | 0.912 | 5 | 78 |
| mobilenet_v3_large | DTD | gray_norm | complete | 1 | 1 | 0.565 | 0.565 | 1 | 16 |
| mobilenet_v3_large | DTD | rgb | complete | 1 | 1 | 0.640 | 0.640 | 1 | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | gray_norm | complete | 4 | 4 | 0.665 | 0.665 | 4 | 65 |
| mobilenet_v3_large | KTH-TIPS2-b | rgb | complete | 4 | 4 | 0.819 | 0.819 | 4 | 65 |
| mobilenet_v3_large | Kylberg | rgb | complete | 4 | 4 | 0.865 | 0.865 | 4 | 66 |
| mobilenet_v3_large | Leather | gray_norm | complete | 5 | 5 | 0.497 | 0.497 | 5 | 82 |
| mobilenet_v3_large | Leather | rgb | complete | 5 | 5 | 0.858 | 0.858 | 5 | 82 |
| resnet18 | DTD | gray_norm | complete | 1 | 1 | 0.597 | 0.597 | 1 | 43 |
| resnet18 | DTD | rgb | complete | 1 | 1 | 0.637 | 0.637 | 1 | 43 |
| resnet18 | KTH-TIPS2-b | gray_norm | complete | 4 | 4 | 0.782 | 0.782 | 4 | 171 |
| resnet18 | KTH-TIPS2-b | rgb | complete | 4 | 4 | 0.798 | 0.798 | 4 | 171 |
| resnet18 | Kylberg | rgb | complete | 4 | 4 | 0.996 | 0.996 | 4 | 171 |
| resnet18 | Leather | gray_norm | complete | 5 | 5 | 0.836 | 0.836 | 5 | 214 |
| resnet18 | Leather | rgb | complete | 5 | 5 | 0.943 | 0.943 | 5 | 214 |

## Каждый запуск

| model | dataset | variant | fold | status | epochs | acc | bal_acc | macro_f1 | seconds | weights | weights_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet18 | Kylberg | rgb | 0 | done | 5 | 1.000 | 1.000 | 1.000 | 34 | checkpoints/baseline_finetune/resnet18__Kylberg__rgb__fold0.pt | 43 |
| resnet18 | Kylberg | rgb | 1 | done | 5 | 0.999 | 0.999 | 0.999 | 34 | checkpoints/baseline_finetune/resnet18__Kylberg__rgb__fold1.pt | 43 |
| resnet18 | Kylberg | rgb | 2 | done | 5 | 1.000 | 1.000 | 1.000 | 34 | checkpoints/baseline_finetune/resnet18__Kylberg__rgb__fold2.pt | 43 |
| resnet18 | Kylberg | rgb | 3 | done | 5 | 0.987 | 0.987 | 0.986 | 34 | checkpoints/baseline_finetune/resnet18__Kylberg__rgb__fold3.pt | 43 |
| resnet18 | KTH-TIPS2-b | rgb | 0 | done | 5 | 0.800 | 0.800 | 0.793 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__rgb__fold0.pt | 43 |
| resnet18 | KTH-TIPS2-b | rgb | 1 | done | 5 | 0.835 | 0.835 | 0.806 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__rgb__fold1.pt | 43 |
| resnet18 | KTH-TIPS2-b | rgb | 2 | done | 5 | 0.769 | 0.769 | 0.759 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__rgb__fold2.pt | 43 |
| resnet18 | KTH-TIPS2-b | rgb | 3 | done | 5 | 0.787 | 0.787 | 0.787 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__rgb__fold3.pt | 43 |
| resnet18 | KTH-TIPS2-b | gray_norm | 0 | done | 5 | 0.894 | 0.894 | 0.894 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__gray_norm__fold0.pt | 43 |
| resnet18 | KTH-TIPS2-b | gray_norm | 1 | done | 5 | 0.692 | 0.692 | 0.685 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__gray_norm__fold1.pt | 43 |
| resnet18 | KTH-TIPS2-b | gray_norm | 2 | done | 5 | 0.781 | 0.781 | 0.750 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__gray_norm__fold2.pt | 43 |
| resnet18 | KTH-TIPS2-b | gray_norm | 3 | done | 5 | 0.760 | 0.760 | 0.759 | 36 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__gray_norm__fold3.pt | 43 |
| resnet18 | DTD | rgb | -1 | done | 5 | 0.637 | 0.636 | 0.632 | 20 | checkpoints/baseline_finetune/resnet18__DTD__rgb__fold-1.pt | 43 |
| resnet18 | DTD | gray_norm | -1 | done | 5 | 0.597 | 0.597 | 0.593 | 20 | checkpoints/baseline_finetune/resnet18__DTD__gray_norm__fold-1.pt | 43 |
| resnet18 | Leather | rgb | 0 | done | 5 | 0.938 | 0.938 | 0.938 | 29 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold0.pt | 43 |
| resnet18 | Leather | rgb | 1 | done | 5 | 0.969 | 0.969 | 0.970 | 29 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold1.pt | 43 |
| resnet18 | Leather | rgb | 2 | done | 5 | 0.956 | 0.956 | 0.956 | 29 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold2.pt | 43 |
| resnet18 | Leather | rgb | 3 | done | 5 | 0.940 | 0.940 | 0.941 | 29 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold3.pt | 43 |
| resnet18 | Leather | rgb | 4 | done | 5 | 0.912 | 0.913 | 0.913 | 29 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold4.pt | 43 |
| resnet18 | Leather | gray_norm | 0 | done | 5 | 0.822 | 0.822 | 0.826 | 29 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold0.pt | 43 |
| resnet18 | Leather | gray_norm | 1 | done | 5 | 0.829 | 0.829 | 0.830 | 29 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold1.pt | 43 |
| resnet18 | Leather | gray_norm | 2 | done | 5 | 0.858 | 0.858 | 0.858 | 29 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold2.pt | 43 |
| resnet18 | Leather | gray_norm | 3 | done | 5 | 0.821 | 0.821 | 0.822 | 29 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold3.pt | 43 |
| resnet18 | Leather | gray_norm | 4 | done | 5 | 0.850 | 0.850 | 0.853 | 29 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold4.pt | 43 |
| mobilenet_v3_large | Kylberg | rgb | 0 | done | 5 | 0.851 | 0.851 | 0.825 | 31 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__rgb__fold0.pt | 16 |
| mobilenet_v3_large | Kylberg | rgb | 1 | done | 5 | 0.892 | 0.892 | 0.869 | 31 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__rgb__fold1.pt | 16 |
| mobilenet_v3_large | Kylberg | rgb | 2 | done | 5 | 0.892 | 0.892 | 0.869 | 31 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__rgb__fold2.pt | 16 |
| mobilenet_v3_large | Kylberg | rgb | 3 | done | 5 | 0.825 | 0.825 | 0.799 | 31 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__rgb__fold3.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | rgb | 0 | done | 5 | 0.823 | 0.823 | 0.815 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__rgb__fold0.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | rgb | 1 | done | 5 | 0.856 | 0.856 | 0.827 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__rgb__fold1.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | rgb | 2 | done | 5 | 0.782 | 0.782 | 0.770 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__rgb__fold2.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | rgb | 3 | done | 5 | 0.816 | 0.816 | 0.807 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__rgb__fold3.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | gray_norm | 0 | done | 5 | 0.800 | 0.800 | 0.805 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__gray_norm__fold0.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | gray_norm | 1 | done | 5 | 0.662 | 0.662 | 0.644 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__gray_norm__fold1.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | gray_norm | 2 | done | 5 | 0.586 | 0.586 | 0.600 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__gray_norm__fold2.pt | 16 |
| mobilenet_v3_large | KTH-TIPS2-b | gray_norm | 3 | done | 5 | 0.611 | 0.611 | 0.627 | 33 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__gray_norm__fold3.pt | 16 |
| mobilenet_v3_large | DTD | rgb | -1 | done | 5 | 0.640 | 0.640 | 0.640 | 19 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__rgb__fold-1.pt | 16 |
| mobilenet_v3_large | DTD | gray_norm | -1 | done | 5 | 0.565 | 0.565 | 0.557 | 18 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__gray_norm__fold-1.pt | 16 |
| mobilenet_v3_large | Leather | rgb | 0 | done | 5 | 0.849 | 0.849 | 0.851 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold0.pt | 16 |
| mobilenet_v3_large | Leather | rgb | 1 | done | 5 | 0.878 | 0.878 | 0.877 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold1.pt | 16 |
| mobilenet_v3_large | Leather | rgb | 2 | done | 5 | 0.864 | 0.864 | 0.861 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold2.pt | 16 |
| mobilenet_v3_large | Leather | rgb | 3 | done | 5 | 0.854 | 0.854 | 0.854 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold3.pt | 16 |
| mobilenet_v3_large | Leather | rgb | 4 | done | 5 | 0.844 | 0.844 | 0.843 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold4.pt | 16 |
| mobilenet_v3_large | Leather | gray_norm | 0 | done | 5 | 0.553 | 0.553 | 0.544 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold0.pt | 16 |
| mobilenet_v3_large | Leather | gray_norm | 1 | done | 5 | 0.456 | 0.456 | 0.452 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold1.pt | 16 |
| mobilenet_v3_large | Leather | gray_norm | 2 | done | 5 | 0.463 | 0.462 | 0.434 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold2.pt | 16 |
| mobilenet_v3_large | Leather | gray_norm | 3 | done | 5 | 0.489 | 0.489 | 0.480 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold3.pt | 16 |
| mobilenet_v3_large | Leather | gray_norm | 4 | done | 5 | 0.524 | 0.524 | 0.518 | 26 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold4.pt | 16 |
| efficientnet_b0 | Kylberg | rgb | 0 | done | 5 | 1.000 | 1.000 | 1.000 | 53 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__rgb__fold0.pt | 16 |
| efficientnet_b0 | Kylberg | rgb | 1 | done | 5 | 0.997 | 0.997 | 0.997 | 53 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__rgb__fold1.pt | 16 |
| efficientnet_b0 | Kylberg | rgb | 2 | done | 5 | 0.998 | 0.998 | 0.998 | 53 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__rgb__fold2.pt | 16 |
| efficientnet_b0 | Kylberg | rgb | 3 | done | 5 | 0.972 | 0.972 | 0.972 | 53 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__rgb__fold3.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | rgb | 0 | done | 5 | 0.857 | 0.857 | 0.858 | 57 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__rgb__fold0.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | rgb | 1 | done | 5 | 0.815 | 0.815 | 0.788 | 57 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__rgb__fold1.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | rgb | 2 | done | 5 | 0.783 | 0.783 | 0.755 | 57 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__rgb__fold2.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | rgb | 3 | done | 5 | 0.792 | 0.792 | 0.786 | 57 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__rgb__fold3.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | gray_norm | 0 | done | 5 | 0.881 | 0.881 | 0.877 | 57 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__gray_norm__fold0.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | gray_norm | 1 | done | 5 | 0.734 | 0.734 | 0.697 | 56 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__gray_norm__fold1.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | gray_norm | 2 | done | 5 | 0.766 | 0.766 | 0.741 | 56 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__gray_norm__fold2.pt | 16 |
| efficientnet_b0 | KTH-TIPS2-b | gray_norm | 3 | done | 5 | 0.746 | 0.746 | 0.748 | 56 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__gray_norm__fold3.pt | 16 |
| efficientnet_b0 | DTD | rgb | -1 | done | 5 | 0.624 | 0.624 | 0.621 | 30 | checkpoints/baseline_finetune/efficientnet_b0__DTD__rgb__fold-1.pt | 16 |
| efficientnet_b0 | DTD | gray_norm | -1 | done | 5 | 0.585 | 0.585 | 0.580 | 31 | checkpoints/baseline_finetune/efficientnet_b0__DTD__gray_norm__fold-1.pt | 16 |
| efficientnet_b0 | Leather | rgb | 0 | done | 5 | 0.897 | 0.897 | 0.898 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold0.pt | 16 |
| efficientnet_b0 | Leather | rgb | 1 | done | 5 | 0.918 | 0.918 | 0.918 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold1.pt | 16 |
| efficientnet_b0 | Leather | rgb | 2 | done | 5 | 0.914 | 0.914 | 0.914 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold2.pt | 16 |
| efficientnet_b0 | Leather | rgb | 3 | done | 5 | 0.921 | 0.921 | 0.922 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold3.pt | 16 |
| efficientnet_b0 | Leather | rgb | 4 | done | 5 | 0.908 | 0.908 | 0.909 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold4.pt | 16 |
| efficientnet_b0 | Leather | gray_norm | 0 | done | 5 | 0.776 | 0.776 | 0.781 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold0.pt | 16 |
| efficientnet_b0 | Leather | gray_norm | 1 | done | 5 | 0.776 | 0.776 | 0.779 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold1.pt | 16 |
| efficientnet_b0 | Leather | gray_norm | 2 | done | 5 | 0.768 | 0.768 | 0.772 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold2.pt | 16 |
| efficientnet_b0 | Leather | gray_norm | 3 | done | 5 | 0.803 | 0.803 | 0.806 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold3.pt | 16 |
| efficientnet_b0 | Leather | gray_norm | 4 | done | 5 | 0.782 | 0.782 | 0.786 | 45 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold4.pt | 16 |

## Все методы (из reports/baselines/comparison/all_methods.csv)

| dataset | protocol | family | method | layer | model | n | acc | acc_lo | acc_hi | f1 | weights_location |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DTD | fixed | Frozen probe | dinov2_b14 | rgb | multi | LR | 1840 | 0.826 | 0.810 | 0.844 | 0.826 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_b14 | rgb | final | LR | 1840 | 0.813 | 0.796 | 0.830 | 0.813 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_b14 | gray_norm | multi | LR | 1840 | 0.805 | 0.788 | 0.824 | 0.803 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_b14 | gray_norm | final | LR | 1840 | 0.795 | 0.777 | 0.814 | 0.793 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_s14 | rgb | multi | LR | 1840 | 0.785 | 0.767 | 0.804 | 0.783 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_s14 | rgb | final | LR | 1840 | 0.784 | 0.765 | 0.802 | 0.783 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_s14 | gray_norm | multi | LR | 1840 | 0.772 | 0.753 | 0.792 | 0.770 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | dinov2_s14 | gray_norm | final | LR | 1840 | 0.766 | 0.747 | 0.786 | 0.765 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | resnet50 | rgb | multi | LR | 1840 | 0.724 | 0.704 | 0.744 | 0.719 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | efficientnet_b0 | rgb | multi | LR | 1840 | 0.685 | 0.664 | 0.707 | 0.682 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | resnet50 | gray_norm | multi | LR | 1840 | 0.683 | 0.661 | 0.704 | 0.681 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | mobilenet_v3_large | rgb | multi | LR | 1840 | 0.683 | 0.661 | 0.705 | 0.680 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | resnet50 | rgb | final | LR | 1840 | 0.680 | 0.659 | 0.701 | 0.678 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | efficientnet_b0 | rgb | final | LR | 1840 | 0.672 | 0.650 | 0.695 | 0.670 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | mobilenet_v3_large | rgb | final | LR | 1840 | 0.668 | 0.646 | 0.691 | 0.667 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | resnet18 | rgb | multi | LR | 1840 | 0.664 | 0.642 | 0.685 | 0.662 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | resnet50 | gray_norm | final | LR | 1840 | 0.648 | 0.626 | 0.669 | 0.645 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Fine-tuned | mobilenet_v3_large | rgb |  | FT | 1840 | 0.640 | 0.619 | 0.662 | 0.640 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__rgb__fold*.pt |
| DTD | fixed | Frozen probe | mobilenet_v3_large | gray_norm | multi | LR | 1840 | 0.638 | 0.616 | 0.660 | 0.636 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Fine-tuned | resnet18 | rgb |  | FT | 1840 | 0.637 | 0.614 | 0.658 | 0.632 | checkpoints/baseline_finetune/resnet18__DTD__rgb__fold*.pt |
| DTD | fixed | Frozen probe | resnet18 | rgb | final | LR | 1840 | 0.627 | 0.604 | 0.648 | 0.625 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Fine-tuned | efficientnet_b0 | rgb |  | FT | 1840 | 0.624 | 0.601 | 0.646 | 0.621 | checkpoints/baseline_finetune/efficientnet_b0__DTD__rgb__fold*.pt |
| DTD | fixed | Frozen probe | mobilenet_v3_large | gray_norm | final | LR | 1840 | 0.622 | 0.601 | 0.645 | 0.621 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | efficientnet_b0 | gray_norm | multi | LR | 1840 | 0.620 | 0.598 | 0.642 | 0.619 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | resnet18 | gray_norm | multi | LR | 1840 | 0.600 | 0.576 | 0.621 | 0.596 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Frozen probe | efficientnet_b0 | gray_norm | final | LR | 1840 | 0.599 | 0.576 | 0.622 | 0.598 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Fine-tuned | resnet18 | gray_norm |  | FT | 1840 | 0.597 | 0.574 | 0.619 | 0.593 | checkpoints/baseline_finetune/resnet18__DTD__gray_norm__fold*.pt |
| DTD | fixed | Fine-tuned | efficientnet_b0 | gray_norm |  | FT | 1840 | 0.585 | 0.562 | 0.607 | 0.580 | checkpoints/baseline_finetune/efficientnet_b0__DTD__gray_norm__fold*.pt |
| DTD | fixed | Frozen probe | resnet18 | gray_norm | final | LR | 1840 | 0.570 | 0.547 | 0.591 | 0.569 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| DTD | fixed | Fine-tuned | mobilenet_v3_large | gray_norm |  | FT | 1840 | 0.565 | 0.543 | 0.588 | 0.557 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__gray_norm__fold*.pt |
| DTD | fixed | LBP+GLCM | lbp+glcm_raw |  | LR | 1840 | 0.309 | 0.288 | 0.331 | 0.300 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | lbp+glcm_norm |  | LR | 1840 | 0.306 | 0.285 | 0.328 | 0.297 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | lbp+glcm_raw |  | RF | 1840 | 0.301 | 0.280 | 0.323 | 0.283 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | lbp |  | RF | 1840 | 0.281 | 0.260 | 0.302 | 0.267 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | lbp+glcm_norm |  | RF | 1840 | 0.281 | 0.261 | 0.301 | 0.266 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | lbp |  | LR | 1840 | 0.273 | 0.252 | 0.294 | 0.264 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | glcm_norm |  | LR | 1840 | 0.158 | 0.141 | 0.175 | 0.136 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | glcm_raw |  | LR | 1840 | 0.132 | 0.116 | 0.147 | 0.111 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | glcm_raw |  | RF | 1840 | 0.127 | 0.111 | 0.142 | 0.121 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | glcm_norm |  | RF | 1840 | 0.121 | 0.107 | 0.135 | 0.115 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | bright (mean,std) |  | LR | 1840 | 0.066 | 0.055 | 0.078 | 0.034 | no weights (hand-crafted features) |
| DTD | fixed | LBP+GLCM | bright (mean,std) |  | RF | 1840 | 0.047 | 0.037 | 0.057 | 0.045 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_b14 | rgb | multi | LR | 4752 | 0.962 | 0.932 | 0.985 | 0.962 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_b14 | rgb | final | LR | 4752 | 0.955 | 0.916 | 0.983 | 0.954 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_b14 | gray_norm | multi | LR | 4752 | 0.937 | 0.901 | 0.967 | 0.936 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_b14 | gray_norm | final | LR | 4752 | 0.930 | 0.891 | 0.964 | 0.929 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_s14 | rgb | multi | LR | 4752 | 0.919 | 0.865 | 0.965 | 0.917 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_s14 | rgb | final | LR | 4752 | 0.918 | 0.867 | 0.964 | 0.917 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_s14 | gray_norm | multi | LR | 4752 | 0.901 | 0.857 | 0.940 | 0.900 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | dinov2_s14 | gray_norm | final | LR | 4752 | 0.899 | 0.860 | 0.935 | 0.898 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | efficientnet_b0 | rgb | multi | LR | 4752 | 0.888 | 0.825 | 0.941 | 0.887 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | efficientnet_b0 | rgb | final | LR | 4752 | 0.878 | 0.812 | 0.934 | 0.878 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | resnet50 | rgb | multi | LR | 4752 | 0.874 | 0.801 | 0.933 | 0.870 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | resnet18 | rgb | multi | LR | 4752 | 0.864 | 0.782 | 0.929 | 0.857 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | mobilenet_v3_large | rgb | multi | LR | 4752 | 0.854 | 0.783 | 0.914 | 0.850 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | mobilenet_v3_large | rgb | final | LR | 4752 | 0.846 | 0.769 | 0.912 | 0.843 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | resnet18 | rgb | final | LR | 4752 | 0.846 | 0.772 | 0.911 | 0.840 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | resnet50 | rgb | final | LR | 4752 | 0.845 | 0.772 | 0.911 | 0.841 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | resnet50 | gray_norm | multi | LR | 4752 | 0.843 | 0.777 | 0.899 | 0.839 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Fine-tuned | mobilenet_v3_large | rgb |  | FT | 4752 | 0.819 | 0.735 | 0.898 | 0.811 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__rgb__fold*.pt |
| KTH-TIPS2-b | cv | Frozen probe | mobilenet_v3_large | gray_norm | multi | LR | 4752 | 0.819 | 0.752 | 0.880 | 0.816 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | mobilenet_v3_large | gray_norm | final | LR | 4752 | 0.816 | 0.748 | 0.876 | 0.815 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Fine-tuned | efficientnet_b0 | rgb |  | FT | 4752 | 0.812 | 0.721 | 0.891 | 0.809 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__rgb__fold*.pt |
| KTH-TIPS2-b | cv | Frozen probe | resnet50 | gray_norm | final | LR | 4752 | 0.805 | 0.741 | 0.865 | 0.803 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | resnet18 | gray_norm | multi | LR | 4752 | 0.804 | 0.727 | 0.870 | 0.799 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Frozen probe | efficientnet_b0 | gray_norm | multi | LR | 4752 | 0.804 | 0.731 | 0.869 | 0.802 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Fine-tuned | resnet18 | rgb |  | FT | 4752 | 0.798 | 0.708 | 0.879 | 0.779 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__rgb__fold*.pt |
| KTH-TIPS2-b | cv | Frozen probe | efficientnet_b0 | gray_norm | final | LR | 4752 | 0.790 | 0.715 | 0.857 | 0.789 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | Fine-tuned | efficientnet_b0 | gray_norm |  | FT | 4752 | 0.782 | 0.696 | 0.850 | 0.780 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__gray_norm__fold*.pt |
| KTH-TIPS2-b | cv | Fine-tuned | resnet18 | gray_norm |  | FT | 4752 | 0.782 | 0.708 | 0.848 | 0.779 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__gray_norm__fold*.pt |
| KTH-TIPS2-b | cv | Frozen probe | resnet18 | gray_norm | final | LR | 4752 | 0.773 | 0.701 | 0.839 | 0.770 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| KTH-TIPS2-b | cv | LBP+GLCM | lbp+glcm_norm |  | LR | 4752 | 0.697 | 0.626 | 0.768 | 0.689 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | lbp+glcm_raw |  | LR | 4752 | 0.687 | 0.599 | 0.772 | 0.672 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | lbp+glcm_raw |  | RF | 4752 | 0.682 | 0.590 | 0.768 | 0.661 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | Fine-tuned | mobilenet_v3_large | gray_norm |  | FT | 4752 | 0.665 | 0.579 | 0.745 | 0.690 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__gray_norm__fold*.pt |
| KTH-TIPS2-b | cv | LBP+GLCM | lbp |  | LR | 4752 | 0.653 | 0.571 | 0.731 | 0.642 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | lbp+glcm_norm |  | RF | 4752 | 0.650 | 0.562 | 0.731 | 0.636 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | lbp |  | RF | 4752 | 0.599 | 0.514 | 0.680 | 0.582 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | glcm_raw |  | RF | 4752 | 0.587 | 0.497 | 0.669 | 0.571 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | glcm_raw |  | LR | 4752 | 0.555 | 0.465 | 0.636 | 0.541 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | glcm_norm |  | LR | 4752 | 0.496 | 0.422 | 0.569 | 0.495 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | glcm_norm |  | RF | 4752 | 0.493 | 0.412 | 0.570 | 0.484 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | bright (mean,std) |  | LR | 4752 | 0.281 | 0.198 | 0.376 | 0.266 | no weights (hand-crafted features) |
| KTH-TIPS2-b | cv | LBP+GLCM | bright (mean,std) |  | RF | 4752 | 0.276 | 0.213 | 0.342 | 0.270 | no weights (hand-crafted features) |
| Kylberg | cv | Frozen probe | dinov2_b14 | gray_norm | final | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_b14 | rgb | final | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_b14 | rgb | multi | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_s14 | gray_norm | final | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_s14 | gray_norm | multi | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_s14 | rgb | final | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_s14 | rgb | multi | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet50 | gray_norm | multi | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet50 | rgb | multi | LR | 4480 | 1.000 | 1.000 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | dinov2_b14 | gray_norm | multi | LR | 4480 | 1.000 | 0.999 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | mobilenet_v3_large | rgb | multi | LR | 4480 | 1.000 | 0.999 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | mobilenet_v3_large | gray_norm | final | LR | 4480 | 1.000 | 0.999 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | mobilenet_v3_large | gray_norm | multi | LR | 4480 | 1.000 | 0.999 | 1.000 | 1.000 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | mobilenet_v3_large | rgb | final | LR | 4480 | 0.999 | 0.998 | 1.000 | 0.999 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | efficientnet_b0 | gray_norm | final | LR | 4480 | 0.999 | 0.998 | 1.000 | 0.999 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | efficientnet_b0 | gray_norm | multi | LR | 4480 | 0.999 | 0.998 | 1.000 | 0.999 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet50 | gray_norm | final | LR | 4480 | 0.999 | 0.998 | 1.000 | 0.999 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet18 | gray_norm | multi | LR | 4480 | 0.998 | 0.996 | 1.000 | 0.998 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet18 | rgb | multi | LR | 4480 | 0.998 | 0.996 | 1.000 | 0.998 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | efficientnet_b0 | rgb | multi | LR | 4480 | 0.998 | 0.995 | 1.000 | 0.998 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet50 | rgb | final | LR | 4480 | 0.998 | 0.995 | 0.999 | 0.998 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | efficientnet_b0 | rgb | final | LR | 4480 | 0.997 | 0.994 | 0.999 | 0.997 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Fine-tuned | resnet18 | rgb |  | FT | 4480 | 0.996 | 0.991 | 1.000 | 0.996 | checkpoints/baseline_finetune/resnet18__Kylberg__rgb__fold*.pt |
| Kylberg | cv | Frozen probe | resnet18 | rgb | final | LR | 4480 | 0.996 | 0.992 | 0.999 | 0.996 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Frozen probe | resnet18 | gray_norm | final | LR | 4480 | 0.996 | 0.992 | 0.998 | 0.996 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Kylberg | cv | Fine-tuned | efficientnet_b0 | rgb |  | FT | 4480 | 0.992 | 0.986 | 0.998 | 0.992 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__rgb__fold*.pt |
| Kylberg | cv | LBP+GLCM | lbp+glcm_raw |  | LR | 4480 | 0.990 | 0.982 | 0.996 | 0.990 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | lbp+glcm_norm |  | LR | 4480 | 0.989 | 0.981 | 0.995 | 0.989 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | lbp+glcm_norm |  | RF | 4480 | 0.976 | 0.962 | 0.988 | 0.976 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | lbp+glcm_raw |  | RF | 4480 | 0.975 | 0.961 | 0.988 | 0.975 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | lbp |  | LR | 4480 | 0.968 | 0.953 | 0.981 | 0.968 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | glcm_norm |  | LR | 4480 | 0.956 | 0.937 | 0.972 | 0.956 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | glcm_raw |  | LR | 4480 | 0.955 | 0.937 | 0.971 | 0.955 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | glcm_norm |  | RF | 4480 | 0.946 | 0.927 | 0.965 | 0.946 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | glcm_raw |  | RF | 4480 | 0.946 | 0.926 | 0.965 | 0.946 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | lbp |  | RF | 4480 | 0.941 | 0.917 | 0.963 | 0.941 | no weights (hand-crafted features) |
| Kylberg | cv | Fine-tuned | mobilenet_v3_large | rgb |  | FT | 4480 | 0.865 | 0.810 | 0.918 | 0.842 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__rgb__fold*.pt |
| Kylberg | cv | LBP+GLCM | bright (mean,std) |  | RF | 4480 | 0.370 | 0.324 | 0.423 | 0.365 | no weights (hand-crafted features) |
| Kylberg | cv | LBP+GLCM | bright (mean,std) |  | LR | 4480 | 0.364 | 0.315 | 0.419 | 0.351 | no weights (hand-crafted features) |
| Leather | cv | Frozen probe | dinov2_b14 | rgb | multi | LR | 3600 | 0.979 | 0.975 | 0.984 | 0.980 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | rgb | multi | LR | 3600 | 0.972 | 0.966 | 0.978 | 0.972 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | rgb | multi | LR | 3600 | 0.966 | 0.960 | 0.973 | 0.967 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | rgb | multi | LR | 3600 | 0.963 | 0.956 | 0.970 | 0.963 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | rgb | multi | LR | 3600 | 0.962 | 0.956 | 0.968 | 0.962 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | rgb | multi | LR | 3600 | 0.962 | 0.955 | 0.969 | 0.962 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | rgb | final | LR | 3600 | 0.961 | 0.953 | 0.967 | 0.961 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_b14 | rgb | final | LR | 3600 | 0.958 | 0.951 | 0.965 | 0.958 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | rgb | final | LR | 3600 | 0.952 | 0.944 | 0.960 | 0.952 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | gray | multi | LR | 3600 | 0.952 | 0.941 | 0.961 | 0.952 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | rgb | final | LR | 3600 | 0.951 | 0.944 | 0.959 | 0.952 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | rgb_gw | multi | LR | 3600 | 0.947 | 0.939 | 0.954 | 0.947 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Fine-tuned | resnet18 | rgb |  | FT | 3600 | 0.943 | 0.930 | 0.954 | 0.944 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold*.pt |
| Leather | cv | Frozen probe | mobilenet_v3_large | rgb_gw | multi | LR | 3600 | 0.941 | 0.932 | 0.949 | 0.941 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | rgb_gw | multi | LR | 3600 | 0.939 | 0.931 | 0.947 | 0.939 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | gray | multi | LR | 3600 | 0.936 | 0.927 | 0.944 | 0.936 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_b14 | gray_norm | multi | LR | 3600 | 0.934 | 0.926 | 0.943 | 0.934 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | gray | multi | LR | 3600 | 0.934 | 0.921 | 0.946 | 0.935 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | rgb | final | LR | 3600 | 0.933 | 0.924 | 0.942 | 0.933 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | rgb_chnorm | multi | LR | 3600 | 0.931 | 0.923 | 0.940 | 0.932 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | rgb_gw | multi | LR | 3600 | 0.931 | 0.921 | 0.941 | 0.931 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | gray | final | LR | 3600 | 0.931 | 0.919 | 0.941 | 0.931 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | rgb_gw | multi | LR | 3600 | 0.930 | 0.919 | 0.941 | 0.930 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | rgb_chnorm | multi | LR | 3600 | 0.928 | 0.919 | 0.936 | 0.928 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | gray | multi | LR | 3600 | 0.927 | 0.915 | 0.939 | 0.928 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | rgb_gw | final | LR | 3600 | 0.926 | 0.916 | 0.936 | 0.926 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | gray | multi | LR | 3600 | 0.918 | 0.906 | 0.930 | 0.918 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | rgb_gw | final | LR | 3600 | 0.918 | 0.908 | 0.927 | 0.918 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | rgb_gw | final | LR | 3600 | 0.917 | 0.905 | 0.927 | 0.917 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | gray_norm | multi | LR | 3600 | 0.913 | 0.900 | 0.924 | 0.913 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | gray_norm | multi | LR | 3600 | 0.912 | 0.902 | 0.922 | 0.912 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | rgb_chnorm | multi | LR | 3600 | 0.912 | 0.902 | 0.921 | 0.912 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Fine-tuned | efficientnet_b0 | rgb |  | FT | 3600 | 0.912 | 0.901 | 0.923 | 0.912 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold*.pt |
| Leather | cv | Frozen probe | resnet50 | rgb | final | LR | 3600 | 0.906 | 0.893 | 0.918 | 0.906 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | gray | final | LR | 3600 | 0.904 | 0.891 | 0.917 | 0.905 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | rgb_chnorm | final | LR | 3600 | 0.900 | 0.890 | 0.910 | 0.900 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_b14 | gray_norm | final | LR | 3600 | 0.899 | 0.886 | 0.911 | 0.899 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | gray | final | LR | 3600 | 0.895 | 0.882 | 0.908 | 0.895 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | gray_norm | multi | LR | 3600 | 0.895 | 0.882 | 0.906 | 0.894 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | rgb_gw | final | LR | 3600 | 0.894 | 0.883 | 0.905 | 0.895 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | rgb_chnorm | multi | LR | 3600 | 0.888 | 0.876 | 0.899 | 0.888 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | gray | final | LR | 3600 | 0.887 | 0.872 | 0.900 | 0.887 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | dinov2_s14 | gray_norm | final | LR | 3600 | 0.885 | 0.871 | 0.897 | 0.885 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | rgb_chnorm | final | LR | 3600 | 0.884 | 0.873 | 0.895 | 0.885 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | rgb_chnorm | multi | LR | 3600 | 0.881 | 0.867 | 0.893 | 0.881 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | mobilenet_v3_large | gray_norm | multi | LR | 3600 | 0.876 | 0.864 | 0.888 | 0.876 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | rgb_gw | final | LR | 3600 | 0.861 | 0.847 | 0.875 | 0.862 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | gray_norm | multi | LR | 3600 | 0.859 | 0.844 | 0.873 | 0.859 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Fine-tuned | mobilenet_v3_large | rgb |  | FT | 3600 | 0.858 | 0.842 | 0.872 | 0.858 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold*.pt |
| Leather | cv | Frozen probe | mobilenet_v3_large | gray_norm | final | LR | 3600 | 0.856 | 0.843 | 0.870 | 0.857 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | rgb_chnorm | final | LR | 3600 | 0.838 | 0.824 | 0.852 | 0.839 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Fine-tuned | resnet18 | gray_norm |  | FT | 3600 | 0.836 | 0.819 | 0.852 | 0.838 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold*.pt |
| Leather | cv | Frozen probe | efficientnet_b0 | rgb_chnorm | final | LR | 3600 | 0.835 | 0.819 | 0.849 | 0.836 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | LBP+GLCM | lbp+glcm_raw |  | RF | 3600 | 0.834 | 0.818 | 0.850 | 0.835 | no weights (hand-crafted features) |
| Leather | cv | Frozen probe | resnet50 | gray | final | LR | 3600 | 0.831 | 0.815 | 0.846 | 0.831 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | efficientnet_b0 | gray_norm | final | LR | 3600 | 0.828 | 0.811 | 0.843 | 0.829 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | rgb_chnorm | final | LR | 3600 | 0.822 | 0.807 | 0.835 | 0.822 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet18 | gray_norm | final | LR | 3600 | 0.817 | 0.800 | 0.833 | 0.817 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | Frozen probe | resnet50 | gray_norm | final | LR | 3600 | 0.806 | 0.789 | 0.821 | 0.806 | checkpoints/pretrained/<pretrained backbone> (frozen, not trained) |
| Leather | cv | LBP+GLCM | lbp+glcm_norm |  | RF | 3600 | 0.799 | 0.780 | 0.816 | 0.799 | no weights (hand-crafted features) |
| Leather | cv | Fine-tuned | efficientnet_b0 | gray_norm |  | FT | 3600 | 0.781 | 0.764 | 0.797 | 0.785 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold*.pt |
| Leather | cv | LBP+GLCM | lbp+glcm_raw |  | LR | 3600 | 0.741 | 0.723 | 0.759 | 0.740 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | lbp |  | RF | 3600 | 0.738 | 0.717 | 0.757 | 0.737 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | bright (mean,std) |  | RF | 3600 | 0.733 | 0.713 | 0.754 | 0.732 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | lbp+glcm_norm |  | LR | 3600 | 0.722 | 0.704 | 0.739 | 0.720 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | glcm_raw |  | RF | 3600 | 0.695 | 0.675 | 0.714 | 0.696 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | lbp |  | LR | 3600 | 0.657 | 0.638 | 0.676 | 0.650 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | glcm_norm |  | RF | 3600 | 0.656 | 0.636 | 0.677 | 0.656 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | glcm_raw |  | LR | 3600 | 0.596 | 0.576 | 0.616 | 0.590 | no weights (hand-crafted features) |
| Leather | cv | LBP+GLCM | glcm_norm |  | LR | 3600 | 0.553 | 0.532 | 0.574 | 0.534 | no weights (hand-crafted features) |
| Leather | cv | Fine-tuned | mobilenet_v3_large | gray_norm |  | FT | 3600 | 0.497 | 0.475 | 0.517 | 0.491 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold*.pt |
| Leather | cv | LBP+GLCM | bright (mean,std) |  | LR | 3600 | 0.361 | 0.339 | 0.383 | 0.323 | no weights (hand-crafted features) |
