# Adversarial Robustness of CNNs and Vision Transformers

A comparative empirical study of adversarial robustness in convolutional networks (ResNet18) and Vision Transformers (ViT-B/16), covering attack implementation, adversarial training as a defense, and Grad-CAM-based interpretation of how attacks and defenses affect model attention.

**Institution:** University of Tehran, School of Electrical and Computer Engineering
**Course:** Neural Networks and Deep Learning
**Author:** Babak Hosseini Mohtasham
**Full report:** [`CAe_Q1_report.pdf`](./CAe_Q1_report.pdf) *(in Persian)*
**Assignment specification:** [`NNDL_HWe.pdf`](./NNDL_HWe.pdf)

---

## Overview

Convolutional networks and Vision Transformers process images through fundamentally different inductive biases — local, weight-shared filters versus global self-attention — and this project asks whether that architectural difference translates into different behavior under adversarial attack. Starting from clean baseline models, the project implements two gradient-based attacks from scratch, evaluates both architectures against them, applies adversarial training as a defense, and uses Grad-CAM to visualize how the models' attention shifts as a result.

**Objectives:**

1. Investigate whether training on noise-augmented data acts as an implicit regularizer for a CNN, and at what cost to clean accuracy.
2. Compare how much ImageNet pretraining matters for a ViT trained on a small downstream dataset, versus training from scratch.
3. Implement FGSM and PGD attacks and evaluate how much they degrade CNN and ViT accuracy.
4. Apply adversarial training as a defense and assess how much robustness it restores, and at what cost to clean-data accuracy.
5. Use Grad-CAM to examine whether adversarially trained models attend to more semantically meaningful regions of an image.

## Methodology

| Stage | Description |
|---|---|
| **Baseline CNN** | ResNet18 (random init) trained on CIFAR-100, with a parallel run on Gaussian-noise-augmented images (μ=0, σ²=0.05) to test noise as regularization |
| **Baseline ViT** | `torchvision`'s ViT-B/16 trained on Oxford Flowers-102, comparing training from scratch against fine-tuning ImageNet-pretrained weights (backbone frozen, classification head fine-tuned) |
| **Attacks** | FGSM and PGD implemented from scratch under an L∞ norm constraint (ε = 0.1, α = 0.02, 7 steps for PGD), applied via a custom `AdversarialDataLoader` that generates perturbations on the fly |
| **Adversarial training** | Each of the four base models retrained on FGSM-generated adversarial examples, then evaluated for robustness to both FGSM and PGD |
| **Interpretability** | Grad-CAM heatmaps compare model attention on clean vs. adversarial inputs, before and after adversarial training |

Both datasets were evaluated with standard classification metrics — accuracy, precision, recall, and F1 — computed for every model/attack combination.

## Repository Structure

| File | Description |
|---|---|
| [`NNDL_CAe_1.ipynb`](./NNDL_CAe_1.ipynb) | Complete implementation: data preparation, model training, attack code, adversarial training, evaluation, and Grad-CAM visualizations. All cells were executed and outputs preserved. |
| [`CAe_Q1_report.pdf`](./CAe_Q1_report.pdf) | Written report: theoretical background, methodology, full result tables, and discussion (Persian) |
| [`NNDL_HWe.pdf`](./NNDL_HWe.pdf) | Original assignment specification |

### Notebook outline

1. Prepare CIFAR-100 dataset (standard and Gaussian-noise-augmented versions)
2. Train ResNet18 on clean vs. noisy CIFAR-100
3. Prepare Flowers-102 dataset
4. Train ViT from scratch vs. fine-tune an ImageNet-pretrained ViT
5. Implement FGSM and PGD attacks
6. Adversarial training for all four base models
7. Evaluate all model variants on clean and adversarial test data
8. Grad-CAM attention visualizations

## Key Results

**Noise as regularization.** ResNet18 trained on Gaussian-noise-augmented CIFAR-100 reached 39.6% validation accuracy versus 41.5% for the clean-trained model — a modest accuracy cost, consistent with noise acting as a mild regularizer rather than improving raw performance.

**Pretraining dominates ViT performance.** A ViT-B/16 fine-tuned from ImageNet-pretrained weights reached **80.5%** validation accuracy on Flowers-102, while an identical architecture trained from scratch reached only **16.8%** — a direct demonstration of the weak inductive bias of transformers and their dependence on large-scale pretraining when the downstream dataset is small.

**Undefended models are highly vulnerable.** Without any defense, both architectures collapsed under attack: ResNet18 accuracy fell from 34.5% (clean) to effectively 0% under FGSM and 0.3% under PGD; the pretrained ViT fell from 77.3% (clean) to 1.5% under FGSM and 0% under PGD.

**Adversarial training helps — but unevenly, and less so for ViT under PGD.**

| Model | Clean | FGSM | PGD |
|---|---|---|---|
| ResNet18 (undefended) | 34.5% | 0.01% | 0.3% |
| ResNet18 (adv. trained) | 21.7% | **67.9%** | 23.6% |
| Noisy ResNet18 (undefended) | 32.9% | 0.01% | 0.6% |
| Noisy ResNet18 (adv. trained) | 23.9% | **55.2%** | 7.4% |
| Pretrained ViT (undefended) | 77.3% | 1.5% | 0.0% |
| Pretrained ViT (adv. trained) | 65.1% | **12.3%** | 0.0% |

Adversarial training substantially recovers FGSM robustness for ResNet18 (up to ~68% accuracy) but only partially generalizes to the stronger, iterative PGD attack, and consistently trades away clean-data accuracy. The pretrained ViT benefits far less from FGSM-based adversarial training and remains completely broken (0% accuracy) under PGD even after defense — suggesting the defense recipe used here transfers poorly across architectures and does not close the gap for transformers against stronger iterative attacks.

**Grad-CAM confirms the mechanism where the defense works.** For adversarially trained ResNet18, attention heatmaps shift from diffuse or misdirected activation under attack back toward semantically relevant image regions — visually corroborating the accuracy recovery seen under FGSM.

## Reproducing the Results

The notebook is self-contained and was developed on Google Colab.

1. Open [`NNDL_CAe_1.ipynb`](./NNDL_CAe_1.ipynb) in Google Colab or Jupyter.
2. Run all cells from top to bottom. Key dependencies (`torchinfo`, `grad-cam`) are installed within the notebook; `torch`, `torchvision`, and `scikit-learn` are otherwise assumed to be available.
3. A GPU runtime is strongly recommended — the notebook trains 8 model variants in total (4 baseline + 4 adversarially trained) across two datasets.
4. All outputs (training curves, evaluation tables, adversarial examples, Grad-CAM heatmaps) are already preserved in the notebook and can be reviewed directly on GitHub without re-execution.

## Notes on Scope

- CIFAR-100 experiments use a fixed random subsample of 10,000 training images (rather than the full 50,000) to keep training time manageable within the assignment's scope; this should be kept in mind when comparing reported accuracies to full-dataset CIFAR-100 benchmarks.
- ViT experiments use `torchvision.models.vit_b_16`; the "pretrained" variant uses frozen ImageNet-pretrained weights with only the classification head fine-tuned.
- Attacks are implemented from scratch (not via an adversarial-robustness library) to demonstrate a working understanding of the underlying gradient-based perturbation mechanics.
