# Lab 11: Robust, secure and responsible AI

![python](https://img.shields.io/badge/python-3.11-blue) ![pytorch](https://img.shields.io/badge/PyTorch-2.3.1-ee4c2c) ![seed](https://img.shields.io/badge/seed-42-lightgrey)

Corruption robustness, FGSM attack and adversarial training on the Fashion-MNIST CNN (Lab 8), a fairness audit of an Adult income MLP, a model card, and a bit-flip experiment on int8 weights.
Pavlo Budko, ID 72591, ML Systems, Vistula University. Write-up: `report.md`.

## Layout
```
Lab11/
  config.yaml          all settings (severities, epsilons, seeds)
  src/common.py        data loading ([0,1] pixel space), Lab 8 split, normalisation wrapper
  src/vision.py        tasks 1-2 + stretch: corruptions, FGSM, adversarial training, bit flips
  src/fairness.py      task 3: per-group metrics, demographic parity / equalized odds, reweighing
  model_card.md        task 4
  results/             CSV tables and PNG plots
```
Task 5 (project hardening) lives in `../Project/src/harden.py`, notes in `../Project/HARDENING.md`.

## Run
```bash
cd Lab11
python src/vision.py      # about 10 min on CPU (trains the adversarial model, saves checkpoints/)
python src/fairness.py    # about 2 min
```
`LAB11_EPOCHS=1 python src/vision.py` makes a quick test run (does not save a checkpoint). Needs `../Lab8/checkpoints/float_models.pt`, `../data/FashionMNIST/raw` and `../Project/data/processed/*.csv`.

## Method in short
- The CNN is wrapped with its normalisation, so inputs are images in [0, 1] and perturbations are in pixel units.
- Corruptions: Gaussian noise (sigma 0 to 0.2), Gaussian blur (radius 0 to 2), brightness (0.5 to 1.5), clipped to [0, 1].
- FGSM: `x_adv = clip(x + eps * sign(grad_x loss), 0, 1)`, eps in 0, 0.01, 0.02, 0.03, 0.05, 0.1.
- Adversarial training: from scratch, Adam 1e-3, batch 128, eps 0.03, each batch half clean and half FGSM images made against the current model.
- Fairness: the MLP never sees sex or race; they only define the groups. Mitigation: reweighing on sex. Five seeds, mean and std.
- Bit flips: per-tensor symmetric int8 weights, flip one chosen bit in 200 random weights, 10 trials per bit.

```python
x_adv = (x + eps * x.grad.sign()).clamp(0, 1)
```
