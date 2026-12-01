# xG Deep Learning: Does Seeing the Defense Help?

By **Harsh Katwala** · CSCI 167 Deep Learning · Fall 2026

📄 [Report (PDF)](report/Does%20Seeing%20the%20Defense%20Help%20Deep%20Learning%20xG%20%E2%80%94%20Project%20Report.pdf) · 📊 [Slides (PDF)](presentation/Does%20Seeing%20the%20Defense%20Help%20Deep%20Learning%20xG.pdf) · [Slides (PowerPoint)](presentation/Does%20Seeing%20the%20Defense%20Help%20Deep%20Learning%20xG.pptx)

**Does a model that sees where the defenders and goalkeeper stand predict goals
better than one that only knows shot location and type?**

Yes. On 5,315 held-out men's shots, a set model that reads the freeze frame
(every player's position at the moment of the shot) lowers test log loss from
**0.3008 → 0.2891** compared with an MLP on the classical xG features, and raises
ROC-AUC from **0.781 → 0.800** (5 seeds each; Welch t-test p = 7×10⁻⁵). A CNN on
a rasterized pitch helps too, but less, and it is the least stable model. The set
model's gain carries over to women's football; the CNN's does not clearly (p = 0.34).

Expected goals (xG) is the probability that a shot becomes a goal. This project
compares three deep-learning architectures that see a shot in different ways, on
StatsBomb open data, then tests transfer from men's to women's football.

![Main results](results/plots/main_results.png)

## Results

### Main comparison: men's test set, mean ± std over 5 seeds

| Model | Input | Params | Log loss ↓ | Brier ↓ | ROC-AUC ↑ | ECE ↓ |
|---|---|---|---|---|---|---|
| Logistic regression (reference) | 10 shot features | 11 | 0.3029 | 0.0884 | 0.778 | 0.0144 |
| MLP (baseline) | 10 shot features, no positions | 18,049 | 0.3008 ± 0.0002 | 0.0880 ± 0.0000 | 0.781 ± 0.001 | 0.0144 ± 0.0011 |
| CNN | 40×80 pitch image, 4 channels + shot features | 16,929 | 0.2946 ± 0.0018 | 0.0853 ± 0.0006 | 0.788 ± 0.004 | 0.0138 ± 0.0027 |
| **Set model** (Transformer) | players as a set + shot features | 19,745 | **0.2891 ± 0.0016** | **0.0847 ± 0.0005** | **0.800 ± 0.003** | **0.0113 ± 0.0014** |
| StatsBomb xG (reference) | proprietary | – | 0.2768 | 0.0804 | 0.821 | 0.0187 |

Log loss is the primary metric. Accuracy is not reported, because always predicting
"no goal" scores about 89%. ECE is expected calibration error (10 equal-count bins).

StatsBomb's own xG is still better. It is an industry model trained on far more data,
with extra inputs our models do not get (e.g. technique, assist type, goalkeeper
positioning details). It is a benchmark, not a like-for-like competitor.

### Transfer to women's football (women's test set, 2,951 shots)

| Model | Trained on men's data | Trained on women's data |
|---|---|---|
| Logistic regression | 0.3148 | 0.3133 |
| MLP | 0.3147 ± 0.0006 | 0.3132 ± 0.0006 |
| CNN | 0.3134 ± 0.0026 | 0.3119 ± 0.0026 |
| **Set model** | **0.3055 ± 0.0024** | **0.3028 ± 0.0029** |
| StatsBomb xG | 0.2916 | |

Models trained on men's shots transfer well: they lose at most 0.003 log loss
against the same model trained on women's shots, though the men's training set is
almost twice as large. The set model is still clearly best (Welch p = 7×10⁻⁴ against
the MLP). The CNN's edge over the MLP shrinks to 0.0013 and is not significant
(p = 0.34), so on women's shots only the set model's gain from positions is established.

### Robustness: fraction of training matches (men's test log loss)

| Model | 25% | 50% | 100% |
|---|---|---|---|
| MLP | 0.3022 ± 0.0008 | 0.3016 ± 0.0005 | 0.3008 ± 0.0002 |
| CNN | 0.3071 ± 0.0082 | 0.2983 ± 0.0034 | 0.2946 ± 0.0018 |
| Set model | 0.2960 ± 0.0031 | 0.2907 ± 0.0027 | 0.2891 ± 0.0016 |

The CNN degrades the most: with 25% of the data it is worse than the MLP and its
spread across seeds is 10× larger. The set model trained on 25% of the data still
beats the MLP trained on all of it.

### Hyperparameter study on the set model (validation set, 5 seeds)

| Setting | Val log loss | Val AUC | Val ECE | Epochs to best | Train time (s) |
|---|---|---|---|---|---|
| Baseline (no weighting, no mirror) | 0.2744 ± 0.0013 | 0.788 ± 0.002 | 0.0097 ± 0.0023 | 31 ± 14 | 319 ± 109 |
| Class weighting, `pos_weight = 9` | 0.5061 ± 0.0141 | 0.767 ± 0.020 | 0.2641 ± 0.0121 | 6 ± 6 | 117 ± 44 |
| Mirror augmentation (flip y) | 0.2732 ± 0.0019 | 0.792 ± 0.002 | 0.0112 ± 0.0021 | 37 ± 16 | 261 ± 69 |
| DeepSets encoder instead of Transformer | 0.2733 ± 0.0009 | 0.790 ± 0.002 | 0.0085 ± 0.0019 | 43 ± 11 | 38 ± 8 |

- **Class weighting** wrecks calibration as expected: the mean prediction is 0.37
  against a true goal rate of 0.10 (ECE 0.26). Unlike the textbook expectation, it did not even improve AUC here.
- **Mirror augmentation** gives a small, consistent gain (the pitch is symmetric).
- **DeepSets** matches the Transformer at a third of the parameters and an eighth of the
  training time, so attention between players adds little on this data.

These choices were made on validation only; the reported set model is the
baseline configuration, chosen before looking at any test results, so the test set was never used to pick it.

### Plots

| Calibration (men's test) | Learning curves (seed 0) |
|---|---|
| ![calibration](results/plots/calibration_men_test.png) | ![learning curves](results/plots/learning_curves.png) |

All models are well calibrated. The CNN overfits fast (best validation loss around
epoch 5 while its training loss keeps falling); the MLP and set model train smoothly.

**Where the freeze frame changes the prediction most.** Top row: shots with a clear
lane or a goalkeeper out of position, which the position-blind MLP underrates. Bottom row: shots crowded by defenders that it
overrates.

![positions effect](results/plots/positions_effect.png)

Error analysis (highest-xG misses, lowest-xG goals, biggest disagreements with
StatsBomb): [results/plots/error_analysis_set.png](results/plots/error_analysis_set.png).

## Method

**Data.** StatsBomb open data: 56,351 non-penalty shots with a freeze frame.

| Group | Competitions | Role | Train / val / test shots (matches) |
|---|---|---|---|
| Men's | La Liga 2004/05–2020/21 (Barcelona matches), Premier League 2015/16, World Cups 2018 & 2022, Euro 2020 & 2024 | train / val / test | 25,491 (1,034) / 5,525 (224) / 5,315 (218) |
| Women's | FA WSL (4 seasons), Women's World Cups 2019 & 2023, Women's Euro 2022 & 2025, Serie A Women 2023/24 | transfer test | 13,966 (536) / 3,103 (117) / 2,951 (112) |

Splits are by `match_id` (never by shot, to avoid leakage), 70 / 15 / 15 within every
competition-season, with a fixed seed; the IDs are saved in `data/splits.json`.
The goal rate is 10–11% in every split.

**Models.** All three see the same 10 shot features (distance, angle to the goal mouth,
body part, shot type, under pressure, first-time). The CNN and set model also see
the players, so any gain over the MLP measures what the positions add.

- **MLP**: 10 features → 128 → 128 → 1, ReLU, dropout 0.2.
- **CNN**: attacking half rasterized to 40 × 80 with channels shooter / teammates /
  defenders / goalkeeper → 3 conv blocks (conv-BN-ReLU-maxpool) → dense 32, joined with the shot features.
- **Set model**: each player as [x, y, dx and dy to the shooter, teammate flag, keeper flag],
  padded to 22 with a mask → 2-layer Transformer encoder (d = 32, 4 heads) → masked
  mean + max pooling, joined with the shot features. Order-invariant, as the data is.

**Training.** Identical for every model: binary cross-entropy, Adam (lr 1e-3, batch 256),
early stopping on validation log loss (patience 10, max 100 epochs), best checkpoint kept.
Five seeds per setting. Trainable parameters are kept in the same range (17–20k).
Every run logs its config, seed, metrics, package versions, hardware and training time
to `results/runs.csv`. Experiments ran on CPU (24 threads), 75 runs in about 30 minutes with 8 parallel workers.

**Significance.** Welch's t-test on test log loss across the 5 seeds of each model
(`results/table_significance.csv`, made by `python -m src.evaluate`). Welch rather than
a paired test, because seed k of one model and seed k of another share nothing.

| Comparison | Men's test (men-trained) | Women's test (men-trained) | Women's test (women-trained) |
|---|---|---|---|
| Set model vs MLP | −0.0117, p = 7.2×10⁻⁵ | −0.0092, p = 7.3×10⁻⁴ | −0.0104, p = 9.7×10⁻⁴ |
| CNN vs MLP | −0.0062, p = 1.5×10⁻³ | −0.0013, p = 0.34 | −0.0013, p = 0.33 |
| Set model vs CNN | −0.0055, p = 1.0×10⁻³ | −0.0079, p = 1.1×10⁻³ | −0.0091, p = 7.4×10⁻⁴ |

Entries are the mean difference in log loss (negative = first model better) and the Welch p-value.

## Limitations

- La Liga data covers Barcelona matches only, mostly the Messi era: the men's set is biased toward one team's shots.
- One data provider. Freeze frames are a single snapshot: no player velocities, no ball height, no shot speed.
- StatsBomb's xG uses inputs and data we do not have, so it is a reference, not a fair rival.
- Hyperparameters of the three architectures were set once, not tuned per model; a tuned CNN could close part of its gap.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.data                       # download shots (cached), build data/shots.parquet + splits
python -m src.train --references         # logistic regression + StatsBomb xG
python -m src.train --all --workers 8    # 75 runs: 3 models x 5 seeds x experiments (resumable)
python -m src.evaluate                   # tables -> results/tables.md, plots -> results/plots/
```

### Load a saved checkpoint

The best weights of all 75 runs are in `results/checkpoints/<run_id>.pt` (5.8 MB in all), where
`run_id` is the experiment name plus the seed, e.g. `set_s0`, `cnn_frac25_s3`. `load_model` rebuilds the
architecture from the run's saved config (`results/runs/<run_id>.json`) and loads the weights:

```python
from src.train import load_model, get_data, split_index, predict
from src.features import subset

model = load_model("set_s0")                    # set model, seed 0, in eval mode
shots, T = get_data()                            # needs data/shots.parquet (python -m src.data)
idx = split_index(shots, "men", "test")
xg = predict(model, subset(T, idx))              # one xG per men's test shot
```

This reproduces the logged test log loss exactly. Without the checkpoints, all 75 runs retrain
from scratch in about 30 minutes on a CPU with `python -m src.train --all --workers 8`.

One run: `python -m src.train --config set --seed 0`
(override anything: `--set training.pos_weight=9 name=my_run`).

The notebooks show every step with outputs; they only call code in `src/`:
`01_data` (counts, goal rates), `02_features` (the three inputs), `03_train` (runs,
learning curves, study), `04_analysis` (results, transfer, robustness, error analysis).

## Layout

```
notebooks/   01_data, 02_features, 03_train, 04_analysis
src/         data.py, features.py, models.py, train.py, evaluate.py, utils.py
configs/     base.yaml + one YAML per model / study setting
results/     tables (csv, md), plots/, runs/ (one JSON per run), history/, preds/, checkpoints/, runs.csv
presentation/  slides (.pptx and .pdf)
report/        project report (PDF)
```

## Data

Data provided by [StatsBomb Open Data](https://github.com/statsbomb/open-data),
loaded with `statsbombpy`.
