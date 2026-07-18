# Ionic Liquid Viscosity Prediction

A machine learning pipeline predicting the viscosity of ionic liquids (ILs) from their molecular structure, built for a computational chemistry hackathon (DA1100 Quiz 2). Combines domain-informed chemical feature engineering with a tuned LightGBM/XGBoost ensemble.

**Result: Class rank 10/52** — Public score: 0.69362, Private score: 0.69606 (OOF R² ≈ 0.943 on the blended ensemble).

## Problem

Predict the viscosity of ionic liquids — a class of highly tunable, thermally stable materials relevant to greener industrial processes — from their cation/anion molecular structure (given as SMILES strings) and temperature. Viscosity governs how these fluids flow and transfer mass, making it a key property for real-world application design.

## Approach

### Data cleaning
- Constrained temperature to a physically realistic range (150 K – 750 K) and the target (log-viscosity) to a physically meaningful range (-3 to 12), removing outliers that don't correspond to real ionic liquid behavior
- Found and fixed string anomalies in the chemical name fields (leading/trailing whitespace, inconsistent casing, stray quotation marks) that were silently breaking merges with the SMILES structure dataset

### Feature engineering — chemistry-grounded, not generic
Rather than throwing raw SMILES strings at a model, ~98 features were engineered per cation/anion pair, each tied to a physical mechanism believed to actually drive viscosity:

| Feature group | What it captures | Why it matters for viscosity |
|---|---|---|
| Atomic composition | Molecular weight, heavy/electronegative atom counts | Heavier molecules and larger atoms increase van der Waals forces and inertial resistance to flow |
| Hydrogen bonding | Donor/acceptor counts ("velcro score") | Hydrogen bonds create sticky intermolecular networks that resist flow |
| Aromaticity | Ring structure count, pi-stacking score | Flat aromatic rings can stack into ordered layers, creating internal friction |
| LogP proxy | Hydrophobicity, alkyl chain length | Long flexible chains physically entangle, driving viscosity up via steric hindrance |
| E-state proxy | Buried vs. peripheral charge location | Charge location dictates electrostatic ion-pairing strength, which locks molecules in place |
| Symmetry | Structural mirror symmetry, branch diversity | Symmetric molecules pack tightly and resist flow; irregular branching disrupts packing |
| Family flags | Chemical family classification (e.g. Imidazolium, TFSI) | Different ion cores have distinct baseline mobility and pairing behavior |
| RDKit structural descriptors | Exact mass/charge matrices, 3D shape indices (Kappa3) | Quantifies molecular bulkiness and how easily molecules slide past each other |

After generating 98 features, importance-based selection (via cross-validated LightGBM split importance) narrowed this to the **57 most predictive features**, reducing dimensionality without sacrificing signal.

### Modeling: hybrid ensemble
- **LightGBM + XGBoost blend** — chosen deliberately for their different tree-growth strategies: LightGBM grows leaf-wise (greedily optimizing largest error reduction), while XGBoost grows depth-wise (more balanced, cautious splits). Blending captures complementary non-linear patterns neither model alone would catch as well.
- **Optuna hyperparameter tuning** for both base models independently
- **Learned ensemble weighting**: rather than a naive average, a Ridge regression was trained on the two models' out-of-fold predictions to find the optimal blend weights — letting the data determine how much to trust each model rather than assuming a 50/50 split

### What didn't work — and why it was abandoned
A residual-correction step was explored: training a `RandomForestRegressor` to predict and correct the primary ensemble's leftover errors. Under proper cross-validation, this showed **no real improvement** (OOF R² actually dropped slightly, from 0.9427 to 0.9423) while adding meaningful computational complexity. It was abandoned — a useful negative result confirming the core hybrid ensemble had already captured the available signal in the data, rather than chasing marginal gains that didn't hold up under validation.

## Results

- **Public leaderboard score: 0.69362**
- **Private leaderboard score: 0.69606**
- **Class rank: 10/52**
- **Blended ensemble OOF R²: ≈0.9427**

Public and private scores are close, indicating the model generalized well rather than overfitting to the public split.

See `report.pdf` for the full write-up, including feature importance plots and true-vs-predicted diagnostics.

## Repository Structure

```
ionic-liquid-viscosity-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── solution_pipeline.ipynb   # Full pipeline: cleaning → feature engineering → ensemble modeling
└── report.pdf                # Written methodology report with figures
```

## Data

Training data (`train.csv`, `test.csv`, `smiles.csv`) was provided by the hackathon organizers and is not included in this repository, in line with typical competition data terms. The pipeline expects a `./data/` directory containing these three files with cation/anion SMILES columns (`Cat_sm`, `An_sm`), a temperature column (`T`), and the target `Viscosity_Pa_s` for training data.

## Tech Stack

- LightGBM, XGBoost — gradient boosting base models
- Optuna — Bayesian hyperparameter tuning
- scikit-learn — Ridge blending, cross-validation, RandomForestRegressor (residual experiment)
- RDKit — molecular structure parsing and descriptor calculation
- pandas, NumPy

## License

MIT
