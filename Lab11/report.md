# Lab 11 report: Robust, secure and responsible AI

Pavlo Budko, ID 72591. Seed 42. Code: `src/vision.py`, `src/fairness.py`; tables and plots in `results/`.

## Goal
Check how the Fashion-MNIST CNN behaves under corruptions and FGSM attacks, try adversarial training, audit an Adult income model for fairness, and write a model card.

## Method
- Corruptions on the test set in [0, 1] pixel space: Gaussian noise, blur, brightness.
- FGSM, `x_adv = clip(x + eps * sign(grad), 0, 1)`. Adversarial training from scratch with eps 0.03, each batch half clean and half FGSM.
- Fairness: MLP without sex and race inputs, groups only for evaluation, 5 seeds. One mitigation: reweighing on sex.
- Bit flips in int8 weights (stretch): 200 random flips per trial, 10 trials per bit.

## Results
Corruptions (test accuracy, standard / adversarially trained):

| corruption | standard | adversarial |
|---|---|---|
| clean | 0.9152 | 0.9038 |
| noise sigma 0.1 | 0.862 | 0.892 |
| noise sigma 0.2 | 0.709 | 0.784 |
| blur radius 1 | 0.851 | 0.850 |
| blur radius 2 | 0.605 | 0.637 |
| brightness 0.5 | 0.871 | 0.867 |
| brightness 1.5 | 0.900 | 0.899 |

FGSM accuracy:

| eps | 0 | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|---|
| standard | 0.915 | 0.801 | 0.672 | 0.393 | 0.185 |
| adversarial | 0.904 | 0.877 | 0.847 | 0.757 | 0.587 |

At the training eps 0.03: standard 0.564, adversarial 0.820, for a clean accuracy cost of 1.1 points.

Fairness on Adult (mean of 5 seeds, race gap only counts groups with n of at least 400):

| | accuracy | sex DP diff | sex EO diff | race DP diff | race EO diff |
|---|---|---|---|---|---|
| baseline | 0.864 | 0.162 | 0.062 | 0.134 | 0.070 |
| reweighing on sex | 0.857 | 0.089 | 0.130 | 0.125 | 0.065 |

Bit flips: accuracy stays at 0.920 to 0.922 for every bit; the worst case is bit 5 with 0.914 (min over trials), the sign bit gives 0.9185 at worst.

## Conclusions
1. The standard CNN is fragile to FGSM (0.915 to 0.564 at eps 0.03), but a cheap adversarial training run brings it to 0.820 for only about one point of clean accuracy. It also helps with noise and a bit with blur, but not with brightness.
2. On Adult the model predicts positive much more for men than for women (gap 0.162). Reweighing cuts that gap to 0.089 and costs 0.7 points of accuracy, but the equalized odds gap grows from 0.062 to 0.130, so one fairness number improved while another got worse. The race gap barely changed because the mitigation only used sex.
3. Flipping 200 random bits in the int8 weights hardly changes accuracy of this small CNN, so random bit flips are not its main risk. FGSM, an attacker who picks the input, is a much bigger one. (I only tested random flips, not targeted ones.)
