# Model card: Adult income classifier (project model)

Pavlo Budko, ID 72591, ML Systems, Vistula University. Numbers come from `Lab11/results/` and `Project/hardening/`.

## Model details
- Type: MLP 107-128-64-1 (22,145 parameters), ReLU, sigmoid output, PyTorch; exported to ONNX for the prototype service.
- Training: Adam 1e-3, batch 256, up to 20 epochs, best validation loss kept, seed 42, 10% stratified validation split.
- Versions: `baseline.pt` (Project), `hardened.pt` (class weight 2, 15% corruption augmentation, threshold picked on validation data; `Project/HARDENING.md`).

## Intended use
- Course demonstration of a full ML pipeline on a public dataset: predict whether a person's yearly income is above 50K USD from census attributes.
- Not for decisions about real people (hiring, credit, housing, insurance, benefits). The data is from 1994 and the label is income, not merit or need.

## Data
- UCI Adult (census income), about 48K rows, 24% positive. Train/test split as in the Project data pipeline; categorical columns one-hot, numeric columns standardised, two engineered features (capital net, hours per age).
- Known issues: old US data, only some race groups are large (Amer-Indian-Eskimo and Other have about 130 test rows each), income labels are binary, missing values were imputed.
- In the fairness audit the model is trained without the sex and race columns; they are used only to form groups.

## Metrics (test set)
| model | accuracy | F1 | recall | AUC |
|---|---|---|---|---|
| baseline | 0.863 | 0.693 | 0.646 | 0.916 |
| hardened (mean of 3 seeds) | 0.845 | 0.698 | 0.748 | 0.915 |

Fairness (five seeds, see `Lab11/results/fairness_summary.csv` and `fairness_groups.csv`): per-group accuracy, positive rate, TPR, FPR; demographic parity difference and equalized odds difference for sex and race, before and after reweighing on sex.

Robustness (`Project/hardening/`): F1 under noise, missing numeric values and wrong category values; error slices by occupation, education, age, marital status and sex.

## Limitations
- Low recall for groups with a low share of positives (for example Handlers-cleaners, education-num up to 8, age under 25): the model is conservative at threshold 0.5.
- Drops quickly when category values are wrong (F1 0.69 to 0.60 at 25% wrong categories; 0.67 after hardening).
- Group fairness metrics for small race groups are noisy; the headline race gap uses only groups with n of at least 400.
- Removing sex and race from the inputs does not remove bias: other columns (relationship, marital status, occupation, hours) are correlated with them.
- Reweighing on sex lowers the demographic parity gap but can raise the equalized odds gap; the two criteria cannot both be satisfied when base rates differ.

## Ethical considerations
- The labels reflect historical differences in pay, so a model that copies them also copies the gap. Equal prediction rates were not treated as the goal; the trade-offs are reported instead of hidden.
- Using the sensitive attribute at prediction time (per-group thresholds) was not used; reweighing only needs it during training.
- Any real use would need a legal and domain review, monitoring of per-group metrics (Lab 10 service logs), and a human in the loop.

---

# Model card: Fashion-MNIST CNN (Lab 8 baseline and adversarially trained)

- Model: CNN, conv channels 16/32/64, hidden 320, 10 classes, input 28x28 grayscale in [0, 1] (normalisation inside the model). Standard: Adam 1e-3, batch 128, 10 epochs. Adversarial: same recipe, eps 0.03, half clean and half FGSM images in each batch.
- Intended use: course demo of image classification and robustness; not for real clothing or safety-related decisions.
- Data: Fashion-MNIST (60K train, 10K test), clean studio-like images only.
- Metrics: clean accuracy, accuracy under noise / blur / brightness changes, accuracy under FGSM for eps 0 to 0.1 (see `Lab11/results/`).
- Limitations: drops quickly under strong blur and under FGSM (white-box, single step; other attacks such as PGD are stronger and were not tested); adversarial training costs clean accuracy; random int8 weight bit flips (200 per trial) changed accuracy by less than 1 point for the standard model.
- Ethical considerations: low risk because the task is clothing; the same recipe on a real-world system would need a stronger threat model.
