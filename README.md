# Detecting climate-linked patterns in mortality data (Zindi)

My first machine learning competition. The task: given a recorded death in Uganda (age, gender, place, date and climate data), predict whether the death was **climate-sensitive**.

**Best score:** **0.8425**

I went from not understanding the challenge to a clean, honest model scoring 0.84. This repo shares the code and what I learned.

---

## The challenge in one picture

```
 death record  ──►  model  ──►  probability (0 to 1)
 (age, gender,                    │
  year, place,                    ├─► TargetF1   = 1 if probability >= 0.5
  climate)                        └─► TargetRAUC = the probability itself

 Score = 0.6 × F1 (fixed 0.5 threshold) + 0.4 × ROC-AUC
```

## My journey

| Step | What I changed | Score |
|---|---|---|
| Starter notebook | Baseline | ~0.70 |
| First LightGBM | Tree model on all columns | 0.805 |
| Better features | Age groups, year, season | 0.815 |
| Blend of models | LightGBM + CatBoost + XGBoost + ExtraTrees | 0.822 → 0.83 |
| Feature cleanup | Kept only people + year, removed `zone` | **0.8425** |
| Team blend | My model + teammates' models | 0.8426 |

## The final model

File: [`src/best_model_no_zone.py`](src/best_model_no_zone.py)

- **Features (only 7):** `age`, `gender`, `is_under_5`, `is_baby`, `is_old`, `adult_woman`, `year`
- **Models:** tuned LightGBM, CatBoost, XGBoost and ExtraTrees, each trained with 3 seeds, then averaged
- **Validation:** GroupKFold by village (the model is always tested on villages it never saw)
- **Fair local score:** about 0.822

A second file, [`src/team_combined.py`](src/team_combined.py), blends my model (60%) with two of my teammates' models (20% each).

## What I learned

**1. Simple beat complex.** Age, gender and year carried almost all the signal. Climate columns, map position, seasons, death clusters and neighbour features added nothing once age and year were in.

**2. The data has a ceiling.** About 40% of deaths belong to groups with the exact same profile but different labels. No model can get both right. A "perfect memory" model only reached about 0.823 on my village test, and mine was at 0.822.

**3. Small score changes are often noise.** The test score is measured on a small sample, so the same model can move about ±0.02 by chance. Chasing +0.001 was mostly chasing noise.

**4. Trust your validation.** I tested every idea on villages the model had never seen. That kept me from fooling myself with lucky scores.

**5. Stay inside the rules.** An outside dataset with cause of death for the same people existed. Using it was not allowed, so I didn't.

## Things that did not help

Climate features, outside climate data, seasons and anomalies, map coordinates, interactions, tuning every model with Optuna, class weights, focal loss, calibration, pseudo-labels, stacking, SVM, neural networks, EBM, AdaBoost, Bagging, HistGradientBoosting.

## How to run

1. Download `Train.csv`, `Test.csv` and `climate_features.csv` from the [Zindi competition page](https://zindi.africa) and put them in the main folder of this repo (next to this README). The data is **not** included here, because of the competition rules.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run:
   ```
   python src/best_model_no_zone.py
   ```
   It prints the village check score and saves `final_no_zone.csv`, ready for Zindi.

The notebook [`notebooks/team_guide.ipynb`](notebooks/team_guide.ipynb) explains the same model step by step, with tips.

## Credits

- Team members: *(add your teammates' names and GitHub links here)*. Models 2 and 4 in `team_combined.py` are their work.
- Competition and data: Zindi and the challenge organizers.

## Next steps

- Read the winners' solutions and compare with mine.
- Use these lessons in my next competition.
