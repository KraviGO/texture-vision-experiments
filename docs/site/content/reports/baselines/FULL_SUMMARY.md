# Полная сводка: модели, точность, веса

Дообучено **72 из 72** запусков (3 CNN × 4 датасета × входы × фолды, 5 эпох, GPU RTX 3060). Все веса — `checkpoints/baseline_finetune/*.pt` (72 файлов, 1792 МБ). Протоколы: cv — leave-one-fold-out (Kylberg/KTH 4 фолда, Leather 5), fixed — DTD split1. acc = точность по всем объединённым тестовым предсказаниям, ci95 — доверительный интервал.

## 1. Дообученные модели (по строке на модель, датасет и вариант входа)

| model | dataset | input | protocol | epochs | folds | acc | ci95 | macro_f1 | acc_per_fold | train_min | weights_mb | weights_files |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0 | Kylberg | rgb | cv | 5 | 4 | 0.992 | 0.986-0.998 | 0.992 | 1.000 / 0.997 / 0.998 / 0.972 | 3.519 | 62.800 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__rgb__fold*.pt |
| mobilenet_v3_large | Kylberg | rgb | cv | 5 | 4 | 0.865 | 0.810-0.918 | 0.842 | 0.851 / 0.892 / 0.892 / 0.825 | 2.059 | 65.600 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__rgb__fold*.pt |
| resnet18 | Kylberg | rgb | cv | 5 | 4 | 0.996 | 0.991-1.000 | 0.996 | 1.000 / 0.999 / 1.000 / 0.987 | 2.252 | 171.200 | checkpoints/baseline_finetune/resnet18__Kylberg__rgb__fold*.pt |
| efficientnet_b0 | KTH-TIPS2-b | gray_norm | cv | 5 | 4 | 0.782 | 0.696-0.850 | 0.780 | 0.881 / 0.734 / 0.766 / 0.746 | 3.759 | 62.400 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__gray_norm__fold*.pt |
| efficientnet_b0 | KTH-TIPS2-b | rgb | cv | 5 | 4 | 0.812 | 0.721-0.891 | 0.809 | 0.857 / 0.815 / 0.783 / 0.792 | 3.803 | 62.400 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__rgb__fold*.pt |
| mobilenet_v3_large | KTH-TIPS2-b | gray_norm | cv | 5 | 4 | 0.665 | 0.579-0.745 | 0.690 | 0.800 / 0.662 / 0.586 / 0.611 | 2.213 | 65.200 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__gray_norm__fold*.pt |
| mobilenet_v3_large | KTH-TIPS2-b | rgb | cv | 5 | 4 | 0.819 | 0.735-0.898 | 0.811 | 0.823 / 0.856 / 0.782 / 0.816 | 2.182 | 65.200 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__rgb__fold*.pt |
| resnet18 | KTH-TIPS2-b | gray_norm | cv | 5 | 4 | 0.782 | 0.708-0.848 | 0.779 | 0.894 / 0.692 / 0.781 / 0.760 | 2.381 | 170.800 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__gray_norm__fold*.pt |
| resnet18 | KTH-TIPS2-b | rgb | cv | 5 | 4 | 0.798 | 0.708-0.879 | 0.779 | 0.800 / 0.835 / 0.769 / 0.787 | 2.392 | 170.800 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__rgb__fold*.pt |
| efficientnet_b0 | DTD | gray_norm | fixed | 5 | 1 | 0.585 | 0.562-0.607 | 0.580 | 0.585 | 0.509 | 15.800 | checkpoints/baseline_finetune/efficientnet_b0__DTD__gray_norm__fold*.pt |
| efficientnet_b0 | DTD | rgb | fixed | 5 | 1 | 0.624 | 0.601-0.646 | 0.621 | 0.624 | 0.506 | 15.800 | checkpoints/baseline_finetune/efficientnet_b0__DTD__rgb__fold*.pt |
| mobilenet_v3_large | DTD | gray_norm | fixed | 5 | 1 | 0.565 | 0.543-0.588 | 0.557 | 0.565 | 0.303 | 16.500 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__gray_norm__fold*.pt |
| mobilenet_v3_large | DTD | rgb | fixed | 5 | 1 | 0.640 | 0.619-0.662 | 0.640 | 0.640 | 0.311 | 16.400 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__rgb__fold*.pt |
| resnet18 | DTD | gray_norm | fixed | 5 | 1 | 0.597 | 0.574-0.619 | 0.593 | 0.597 | 0.334 | 42.800 | checkpoints/baseline_finetune/resnet18__DTD__gray_norm__fold*.pt |
| resnet18 | DTD | rgb | fixed | 5 | 1 | 0.637 | 0.614-0.658 | 0.632 | 0.637 | 0.339 | 42.800 | checkpoints/baseline_finetune/resnet18__DTD__rgb__fold*.pt |
| efficientnet_b0 | Leather | gray_norm | cv | 5 | 5 | 0.781 | 0.764-0.797 | 0.785 | 0.776 / 0.776 / 0.768 / 0.803 / 0.782 | 3.762 | 78.000 | checkpoints/baseline_finetune/efficientnet_b0__Leather__gray_norm__fold*.pt |
| efficientnet_b0 | Leather | rgb | cv | 5 | 5 | 0.912 | 0.901-0.923 | 0.912 | 0.897 / 0.918 / 0.914 / 0.921 / 0.908 | 3.757 | 78.000 | checkpoints/baseline_finetune/efficientnet_b0__Leather__rgb__fold*.pt |
| mobilenet_v3_large | Leather | gray_norm | cv | 5 | 5 | 0.497 | 0.475-0.517 | 0.491 | 0.553 / 0.456 / 0.463 / 0.489 / 0.524 | 2.201 | 81.500 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__gray_norm__fold*.pt |
| mobilenet_v3_large | Leather | rgb | cv | 5 | 5 | 0.858 | 0.842-0.872 | 0.858 | 0.849 / 0.878 / 0.864 / 0.854 / 0.844 | 2.198 | 81.500 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__rgb__fold*.pt |
| resnet18 | Leather | gray_norm | cv | 5 | 5 | 0.836 | 0.819-0.852 | 0.838 | 0.822 / 0.829 / 0.858 / 0.821 / 0.850 | 2.397 | 213.500 | checkpoints/baseline_finetune/resnet18__Leather__gray_norm__fold*.pt |
| resnet18 | Leather | rgb | cv | 5 | 5 | 0.943 | 0.930-0.954 | 0.944 | 0.938 / 0.969 / 0.956 / 0.940 / 0.912 | 2.399 | 213.500 | checkpoints/baseline_finetune/resnet18__Leather__rgb__fold*.pt |

## 2. Лучшая конфигурация каждого метода по датасетам (дообученные / замороженные / ручные признаки)

| dataset | family | model | best_config | protocol | acc | ci95 | macro_f1 | weights |
|---|---|---|---|---|---|---|---|---|
| Kylberg | Frozen probe | dinov2_b14 | gray_norm / final / LR | cv | 1.000 | 1.000-1.000 | 1.000 | checkpoints/pretrained/dinov2_vit_base_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| Kylberg | Frozen probe | dinov2_s14 | gray_norm / final / LR | cv | 1.000 | 1.000-1.000 | 1.000 | checkpoints/pretrained/dinov2_vit_small_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| Kylberg | Frozen probe | resnet50 | gray_norm / multi / LR | cv | 1.000 | 1.000-1.000 | 1.000 | checkpoints/pretrained/resnet50-11ad3fa6.pth (pretrained, NOT trained; LR head not stored) |
| Kylberg | Frozen probe | mobilenet_v3_large | rgb / multi / LR | cv | 1.000 | 0.999-1.000 | 1.000 | checkpoints/pretrained/mobilenet_v3_large-8738ca79.pth (pretrained, NOT trained; LR head not stored) |
| Kylberg | Frozen probe | efficientnet_b0 | gray_norm / final / LR | cv | 0.999 | 0.998-1.000 | 0.999 | checkpoints/pretrained/efficientnet_b0_rwightman-7f5810bc.pth (pretrained, NOT trained; LR head not stored) |
| Kylberg | Frozen probe | resnet18 | gray_norm / multi / LR | cv | 0.998 | 0.996-1.000 | 0.998 | checkpoints/pretrained/resnet18-f37072fd.pth (pretrained, NOT trained; LR head not stored) |
| Kylberg | Fine-tuned | resnet18 | rgb / FT | cv | 0.996 | 0.991-1.000 | 0.996 | checkpoints/baseline_finetune/resnet18__Kylberg__*.pt (trained) |
| Kylberg | Fine-tuned | efficientnet_b0 | rgb / FT | cv | 0.992 | 0.986-0.998 | 0.992 | checkpoints/baseline_finetune/efficientnet_b0__Kylberg__*.pt (trained) |
| Kylberg | LBP+GLCM | lbp+glcm_raw | lbp+glcm_raw / LR | cv | 0.990 | 0.982-0.996 | 0.990 | no weights (hand-crafted features) |
| Kylberg | LBP+GLCM | lbp+glcm_norm | lbp+glcm_norm / LR | cv | 0.989 | 0.981-0.995 | 0.989 | no weights (hand-crafted features) |
| Kylberg | LBP+GLCM | lbp | lbp / LR | cv | 0.968 | 0.953-0.981 | 0.968 | no weights (hand-crafted features) |
| Kylberg | LBP+GLCM | glcm_norm | glcm_norm / LR | cv | 0.956 | 0.937-0.972 | 0.956 | no weights (hand-crafted features) |
| Kylberg | LBP+GLCM | glcm_raw | glcm_raw / LR | cv | 0.955 | 0.937-0.971 | 0.955 | no weights (hand-crafted features) |
| Kylberg | Fine-tuned | mobilenet_v3_large | rgb / FT | cv | 0.865 | 0.810-0.918 | 0.842 | checkpoints/baseline_finetune/mobilenet_v3_large__Kylberg__*.pt (trained) |
| Kylberg | LBP+GLCM | bright (mean,std) | bright (mean,std) / RF | cv | 0.370 | 0.324-0.423 | 0.365 | no weights (hand-crafted features) |
| KTH-TIPS2-b | Frozen probe | dinov2_b14 | rgb / multi / LR | cv | 0.962 | 0.932-0.985 | 0.962 | checkpoints/pretrained/dinov2_vit_base_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| KTH-TIPS2-b | Frozen probe | dinov2_s14 | rgb / multi / LR | cv | 0.919 | 0.865-0.965 | 0.917 | checkpoints/pretrained/dinov2_vit_small_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| KTH-TIPS2-b | Frozen probe | efficientnet_b0 | rgb / multi / LR | cv | 0.888 | 0.825-0.941 | 0.887 | checkpoints/pretrained/efficientnet_b0_rwightman-7f5810bc.pth (pretrained, NOT trained; LR head not stored) |
| KTH-TIPS2-b | Frozen probe | resnet50 | rgb / multi / LR | cv | 0.874 | 0.801-0.933 | 0.870 | checkpoints/pretrained/resnet50-11ad3fa6.pth (pretrained, NOT trained; LR head not stored) |
| KTH-TIPS2-b | Frozen probe | resnet18 | rgb / multi / LR | cv | 0.864 | 0.782-0.929 | 0.857 | checkpoints/pretrained/resnet18-f37072fd.pth (pretrained, NOT trained; LR head not stored) |
| KTH-TIPS2-b | Frozen probe | mobilenet_v3_large | rgb / multi / LR | cv | 0.854 | 0.783-0.914 | 0.850 | checkpoints/pretrained/mobilenet_v3_large-8738ca79.pth (pretrained, NOT trained; LR head not stored) |
| KTH-TIPS2-b | Fine-tuned | mobilenet_v3_large | rgb / FT | cv | 0.819 | 0.735-0.898 | 0.811 | checkpoints/baseline_finetune/mobilenet_v3_large__KTH-TIPS2-b__*.pt (trained) |
| KTH-TIPS2-b | Fine-tuned | efficientnet_b0 | rgb / FT | cv | 0.812 | 0.721-0.891 | 0.809 | checkpoints/baseline_finetune/efficientnet_b0__KTH-TIPS2-b__*.pt (trained) |
| KTH-TIPS2-b | Fine-tuned | resnet18 | rgb / FT | cv | 0.798 | 0.708-0.879 | 0.779 | checkpoints/baseline_finetune/resnet18__KTH-TIPS2-b__*.pt (trained) |
| KTH-TIPS2-b | LBP+GLCM | lbp+glcm_norm | lbp+glcm_norm / LR | cv | 0.697 | 0.626-0.768 | 0.689 | no weights (hand-crafted features) |
| KTH-TIPS2-b | LBP+GLCM | lbp+glcm_raw | lbp+glcm_raw / LR | cv | 0.687 | 0.599-0.772 | 0.672 | no weights (hand-crafted features) |
| KTH-TIPS2-b | LBP+GLCM | lbp | lbp / LR | cv | 0.653 | 0.571-0.731 | 0.642 | no weights (hand-crafted features) |
| KTH-TIPS2-b | LBP+GLCM | glcm_raw | glcm_raw / RF | cv | 0.587 | 0.497-0.669 | 0.571 | no weights (hand-crafted features) |
| KTH-TIPS2-b | LBP+GLCM | glcm_norm | glcm_norm / LR | cv | 0.496 | 0.422-0.569 | 0.495 | no weights (hand-crafted features) |
| KTH-TIPS2-b | LBP+GLCM | bright (mean,std) | bright (mean,std) / LR | cv | 0.281 | 0.198-0.376 | 0.266 | no weights (hand-crafted features) |
| DTD | Frozen probe | dinov2_b14 | rgb / multi / LR | fixed | 0.826 | 0.810-0.844 | 0.826 | checkpoints/pretrained/dinov2_vit_base_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| DTD | Frozen probe | dinov2_s14 | rgb / multi / LR | fixed | 0.785 | 0.767-0.804 | 0.783 | checkpoints/pretrained/dinov2_vit_small_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| DTD | Frozen probe | resnet50 | rgb / multi / LR | fixed | 0.724 | 0.704-0.744 | 0.719 | checkpoints/pretrained/resnet50-11ad3fa6.pth (pretrained, NOT trained; LR head not stored) |
| DTD | Frozen probe | efficientnet_b0 | rgb / multi / LR | fixed | 0.685 | 0.664-0.707 | 0.682 | checkpoints/pretrained/efficientnet_b0_rwightman-7f5810bc.pth (pretrained, NOT trained; LR head not stored) |
| DTD | Frozen probe | mobilenet_v3_large | rgb / multi / LR | fixed | 0.683 | 0.661-0.705 | 0.680 | checkpoints/pretrained/mobilenet_v3_large-8738ca79.pth (pretrained, NOT trained; LR head not stored) |
| DTD | Frozen probe | resnet18 | rgb / multi / LR | fixed | 0.664 | 0.642-0.685 | 0.662 | checkpoints/pretrained/resnet18-f37072fd.pth (pretrained, NOT trained; LR head not stored) |
| DTD | Fine-tuned | mobilenet_v3_large | rgb / FT | fixed | 0.640 | 0.619-0.662 | 0.640 | checkpoints/baseline_finetune/mobilenet_v3_large__DTD__*.pt (trained) |
| DTD | Fine-tuned | resnet18 | rgb / FT | fixed | 0.637 | 0.614-0.658 | 0.632 | checkpoints/baseline_finetune/resnet18__DTD__*.pt (trained) |
| DTD | Fine-tuned | efficientnet_b0 | rgb / FT | fixed | 0.624 | 0.601-0.646 | 0.621 | checkpoints/baseline_finetune/efficientnet_b0__DTD__*.pt (trained) |
| DTD | LBP+GLCM | lbp+glcm_raw | lbp+glcm_raw / LR | fixed | 0.309 | 0.288-0.331 | 0.300 | no weights (hand-crafted features) |
| DTD | LBP+GLCM | lbp+glcm_norm | lbp+glcm_norm / LR | fixed | 0.306 | 0.285-0.328 | 0.297 | no weights (hand-crafted features) |
| DTD | LBP+GLCM | lbp | lbp / RF | fixed | 0.281 | 0.260-0.302 | 0.267 | no weights (hand-crafted features) |
| DTD | LBP+GLCM | glcm_norm | glcm_norm / LR | fixed | 0.158 | 0.141-0.175 | 0.136 | no weights (hand-crafted features) |
| DTD | LBP+GLCM | glcm_raw | glcm_raw / LR | fixed | 0.132 | 0.116-0.147 | 0.111 | no weights (hand-crafted features) |
| DTD | LBP+GLCM | bright (mean,std) | bright (mean,std) / LR | fixed | 0.066 | 0.055-0.078 | 0.034 | no weights (hand-crafted features) |
| Leather | Frozen probe | dinov2_b14 | rgb / multi / LR | cv | 0.979 | 0.975-0.984 | 0.980 | checkpoints/pretrained/dinov2_vit_base_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| Leather | Frozen probe | dinov2_s14 | rgb / multi / LR | cv | 0.972 | 0.966-0.978 | 0.972 | checkpoints/pretrained/dinov2_vit_small_patch14.safetensors (pretrained, NOT trained; LR head not stored) |
| Leather | Frozen probe | efficientnet_b0 | rgb / multi / LR | cv | 0.966 | 0.960-0.973 | 0.967 | checkpoints/pretrained/efficientnet_b0_rwightman-7f5810bc.pth (pretrained, NOT trained; LR head not stored) |
| Leather | Frozen probe | resnet18 | rgb / multi / LR | cv | 0.963 | 0.956-0.970 | 0.963 | checkpoints/pretrained/resnet18-f37072fd.pth (pretrained, NOT trained; LR head not stored) |
| Leather | Frozen probe | resnet50 | rgb / multi / LR | cv | 0.962 | 0.956-0.968 | 0.962 | checkpoints/pretrained/resnet50-11ad3fa6.pth (pretrained, NOT trained; LR head not stored) |
| Leather | Frozen probe | mobilenet_v3_large | rgb / multi / LR | cv | 0.962 | 0.955-0.969 | 0.962 | checkpoints/pretrained/mobilenet_v3_large-8738ca79.pth (pretrained, NOT trained; LR head not stored) |
| Leather | Fine-tuned | resnet18 | rgb / FT | cv | 0.943 | 0.930-0.954 | 0.944 | checkpoints/baseline_finetune/resnet18__Leather__*.pt (trained) |
| Leather | Fine-tuned | efficientnet_b0 | rgb / FT | cv | 0.912 | 0.901-0.923 | 0.912 | checkpoints/baseline_finetune/efficientnet_b0__Leather__*.pt (trained) |
| Leather | Fine-tuned | mobilenet_v3_large | rgb / FT | cv | 0.858 | 0.842-0.872 | 0.858 | checkpoints/baseline_finetune/mobilenet_v3_large__Leather__*.pt (trained) |
| Leather | LBP+GLCM | lbp+glcm_raw | lbp+glcm_raw / RF | cv | 0.834 | 0.818-0.850 | 0.835 | no weights (hand-crafted features) |
| Leather | LBP+GLCM | lbp+glcm_norm | lbp+glcm_norm / RF | cv | 0.799 | 0.780-0.816 | 0.799 | no weights (hand-crafted features) |
| Leather | LBP+GLCM | lbp | lbp / RF | cv | 0.738 | 0.717-0.757 | 0.737 | no weights (hand-crafted features) |
| Leather | LBP+GLCM | bright (mean,std) | bright (mean,std) / RF | cv | 0.733 | 0.713-0.754 | 0.732 | no weights (hand-crafted features) |
| Leather | LBP+GLCM | glcm_raw | glcm_raw / RF | cv | 0.695 | 0.675-0.714 | 0.696 | no weights (hand-crafted features) |
| Leather | LBP+GLCM | glcm_norm | glcm_norm / RF | cv | 0.656 | 0.636-0.677 | 0.656 | no weights (hand-crafted features) |

## 3. Предобученные веса (не дообучались)

| backbone | file | mb | role |
|---|---|---|---|
| resnet18 | checkpoints/pretrained/resnet18-f37072fd.pth | 44.700 | fine-tuned (3 CNN) + frozen probe |
| resnet50 | checkpoints/pretrained/resnet50-11ad3fa6.pth | 97.800 | frozen probe only |
| mobilenet_v3_large | checkpoints/pretrained/mobilenet_v3_large-8738ca79.pth | 21.100 | fine-tuned (3 CNN) + frozen probe |
| efficientnet_b0 | checkpoints/pretrained/efficientnet_b0_rwightman-7f5810bc.pth | 20.500 | fine-tuned (3 CNN) + frozen probe |
| dinov2_s14 | checkpoints/pretrained/dinov2_vit_small_patch14.safetensors | 84.200 | frozen probe only |
| dinov2_b14 | checkpoints/pretrained/dinov2_vit_base_patch14.safetensors | 330.300 | frozen probe only |

У замороженных моделей обучается только логистическая регрессия поверх признаков (эмбеддинги в `artifacts/features/baselines/frozen_probe/emb_*.npy`, сама LR не сохраняется — обучается за секунды). Дообученные CNN сохранены полностью (state_dict после последней эпохи + meta).
