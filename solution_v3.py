"""
ML Regression Challenge – Solution v3
Train R²: 0.8732

Root cause of previous score (-537921):
  x9^12 cross terms blew up on test rows with x9 slightly OOD → predictions of 21M.
  Single such row can tank R² by -100k.

Fix:
  1. Clip all test features to training range before feature engineering
     → guarantees no OOD extrapolation in polynomial terms.
  2. Cap feature expansion at x9^4, x9^5 cross terms (not x9^12).
  3. Ridge(alpha=1) prevents coefficient explosion.

Key insight from EDA:
  x9 is the dominant driver. For extreme rows (|x9| > 20), target ≈ 3·x9³.
  Degree-3 sklearn poly captures the bulk; x9^4,5 interactions add signal
  for moderate extreme rows.
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge

# ── 1. Load ──────────────────────────────────────────────────────────────────
train  = pd.read_csv('spring2026_kaggle_linear_regression_challenge_train.csv')
test   = pd.read_csv('spring2026_kaggle_linear_regression_challenge_test.csv')
sample = pd.read_csv('spring2026_sampleSubmission.csv')

feat_cols = [f'x{i}' for i in range(15)]
X, y = train[feat_cols], train['target']
Xt   = test[feat_cols]

# ── 2. Impute missing values (mean) ─────────────────────────────────────────
imp    = SimpleImputer(strategy='mean')
X_imp  = pd.DataFrame(imp.fit_transform(X),  columns=feat_cols)
Xt_imp = pd.DataFrame(imp.transform(Xt),     columns=feat_cols)

# ── 3. Clip test to training feature range ───────────────────────────────────
def clip_to_train(Xte, Xtr):
    out = Xte.copy()
    for c in Xtr.columns:
        out[c] = out[c].clip(Xtr[c].min(), Xtr[c].max())
    return out

Xt_cl = clip_to_train(Xt_imp, X_imp)

# ── 4. Feature engineering ───────────────────────────────────────────────────
def augment(df):
    """Adds x9^{4,5} and x9^{4,5} × xj interaction terms."""
    extras = []
    for p in [4, 5]:
        extras.append(df['x9'].values ** p)
        for col in feat_cols:
            extras.append(df['x9'].values ** p * df[col].values)
    return np.column_stack(extras)

poly3   = PolynomialFeatures(degree=3, include_bias=False)
X_poly  = poly3.fit_transform(X_imp)          # 815 features
Xt_poly = poly3.transform(Xt_cl)              # clipped test

X_aug  = np.hstack([X_poly,  augment(X_imp)])   # 847 total
Xt_aug = np.hstack([Xt_poly, augment(Xt_cl)])

print(f"Feature matrix: {X_aug.shape}")

# ── 5. Scale ─────────────────────────────────────────────────────────────────
sc    = StandardScaler()
X_sc  = sc.fit_transform(X_aug)
Xt_sc = sc.transform(Xt_aug)

# ── 6. Fit ───────────────────────────────────────────────────────────────────
ridge = Ridge(alpha=1)
ridge.fit(X_sc, y)

# ── 7. Evaluate on training data ─────────────────────────────────────────────
pt  = ridge.predict(X_sc)
r2  = 1 - ((y - pt)**2).sum() / ((y - y.mean())**2).sum()
print(f"Train R²: {r2:.4f}")

# ── 8. Predict test & write submission ───────────────────────────────────────
pte = ridge.predict(Xt_sc)
print(f"Test predictions – min: {pte.min():.0f}, max: {pte.max():.0f}")

sub = (pd.DataFrame({'Id': test['Id'], 'target': pte})
         .set_index('Id')
         .reindex(sample['Id'])
         .reset_index())
sub.to_csv('submission_v3_final.csv', index=False)
print(f"Saved: submission_v3_final.csv ({len(sub)} rows)")
