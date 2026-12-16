# Project hardening notes (Lab 11)

Model: Adult income MLP (`models/baseline.pt`). Code: `src/harden.py`, outputs in `hardening/`. Seeds 42, 43, 44 for the comparison.

## 1. Corruption test (test set, baseline)
| corruption | clean | mild | strong |
|---|---|---|---|
| noise on numeric features (sigma 0.1 / 1.0), F1 | 0.693 | 0.692 | 0.602 |
| missing numeric values (10% / 50%), F1 | 0.693 | 0.676 | 0.596 |
| unseen category (10% / 50% of rows), F1 | 0.693 | 0.680 | 0.629 |
| wrong category value (10% / 50% of rows), F1 | 0.693 | 0.657 | 0.501 |

Wrong category values hurt the most (recall falls from 0.646 to 0.382 at 50%). The model is quite stable to noise.

## 2. Error slices
Baseline F1 0.693, recall 0.646. The worst slices (n at least 200) are mostly groups with few positives: Handlers-cleaners (F1 0.246, recall 0.16), education up to 8 years (0.273, recall 0.17), Other-service (0.310, recall 0.20), Transport-moving (0.380), Separated (0.389). Women have recall 0.595 against 0.655 for men.

## 3. Most serious weakness
Low recall in low-base-rate groups (blue-collar, low education, young): the model almost never says "above 50K" for them, because threshold 0.5 on 24% positive data is conservative. A second weakness is the drop under wrong category values.

## 4. Fix
Class weight 2 on positives, 15% of each batch corrupted during training (random wrong category and missing numeric values), and a decision threshold chosen on the validation set (final run: 0.41, `hardening/hardened_config.json`). Model: `models/hardened.pt`.

## 5. Before and after (mean of 3 seeds, test set)
| variant | accuracy | F1 | recall | worst-slice F1 | F1 wrong category 25% |
|---|---|---|---|---|---|
| plain retrained | 0.864 | 0.687 | 0.626 | 0.251 | 0.583 |
| + validation threshold | 0.846 | 0.702 | 0.758 | 0.303 | 0.628 |
| + class weight 2 | 0.854 | 0.703 | 0.725 | 0.298 | 0.617 |
| + augmentation 15% | 0.864 | 0.685 | 0.620 | 0.251 | 0.640 |
| hardened (all three) | 0.845 | 0.698 | 0.748 | 0.313 | 0.672 |

For the seed-42 model, the worst slices improve a lot: Handlers-cleaners recall 0.16 to 0.38 (F1 0.246 to 0.409), education up to 8 recall 0.17 to 0.24, Craft-repair recall 0.33 to 0.70. AUC does not change (0.916 to 0.915), so the model itself did not get better, the trade-off moved.

## 6. Cost and limits
- Accuracy drops by about 2 points (0.864 to 0.845) and false positives go up (Transport-moving FPR 0.035 to 0.20, Craft-repair 0.046 to 0.22).
- The worst slice F1 is still only about 0.31 to 0.41, so the weakness is reduced, not removed.
- The threshold is tuned on validation data; it should be re-checked if the data changes (Lab 10 drift monitoring).
