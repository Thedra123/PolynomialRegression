# income_predictor_pipeline.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# -----------------------
# 0) Load or generate data
# -----------------------
FNAME = "income_predictor_100.xlsx"
if os.path.exists(FNAME):
    df = pd.read_excel(FNAME)
    print(f"Loaded dataset from {FNAME}")
else:
    # generate synthetic dataset (100 rows)
    n = 500
    df = pd.DataFrame({
        "Age": np.random.randint(20, 66, size=n),
        "EducationLevel": np.random.randint(1, 6, size=n),
        "Experience_years": np.random.randint(0, 41, size=n),
        "WeeklyHours": np.random.randint(20, 61, size=n),
        "CityCostIndex": np.random.randint(1, 11, size=n),
    })
    # true relation + noise
    df["Income_AZN"] = (
        df["EducationLevel"] * 600
        + df["Experience_years"] * 250
        + df["WeeklyHours"] * 50
        + df["CityCostIndex"] * 300
        + np.random.normal(loc=0, scale=1000, size=n)  # noise
    ).round(2)
    print("Generated synthetic dataset (since file not found).")

print(df.head())
print("\nDataset shape:", df.shape)

# -----------------------
# 1) Prepare X, y, impute, split
# -----------------------
X = df[["Age", "EducationLevel", "Experience_years", "WeeklyHours", "CityCostIndex"]]
y = df["Income_AZN"]

imputer = SimpleImputer(strategy="mean")
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_imp, y, test_size=0.2, random_state=RANDOM_STATE
)

print("\nTrain/Test shapes:", X_train.shape, X_test.shape)

# -----------------------
# 2) Baseline Linear Regression
# -----------------------
lin = LinearRegression()
lin.fit(X_train, y_train)

y_train_pred_lin = lin.predict(X_train)
y_test_pred_lin = lin.predict(X_test)

r2_train_lin = r2_score(y_train, y_train_pred_lin)
r2_test_lin = r2_score(y_test, y_test_pred_lin)

print("\n--- Linear Regression ---")
print("Train R²:", round(r2_train_lin, 4))
print("Test  R²:", round(r2_test_lin, 4))

# If R² < 0.7 explain reason
if r2_test_lin < 0.7:
    print("Note: Test R² < 0.7 → model may be too simple, noise is high, or features missing.")

# Cross-validation (5-fold) on whole dataset (imputed)
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores_lin = cross_val_score(lin, X_imp, y, cv=cv, scoring="r2")
print("5-fold CV R² scores:", np.round(cv_scores_lin, 4))
print("Mean CV R²:", round(cv_scores_lin.mean(), 4))

# -----------------------
# 3) Polynomial Regression degree=2 and degree=3 (with scaler)
# -----------------------
def fit_poly_and_report(degree):
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lin", LinearRegression())
    ])
    pipe.fit(X_train, y_train)
    y_train_p = pipe.predict(X_train)
    y_test_p = pipe.predict(X_test)
    r2_tr = r2_score(y_train, y_train_p)
    r2_te = r2_score(y_test, y_test_p)
    cv_scores = cross_val_score(pipe, X_imp, y, cv=cv, scoring="r2")
    return {
        "degree": degree,
        "model": pipe,
        "r2_train": r2_tr,
        "r2_test": r2_te,
        "cv_mean": cv_scores.mean(),
        "cv_scores": cv_scores
    }

poly2 = fit_poly_and_report(2)
poly3 = fit_poly_and_report(3)

print("\n--- Polynomial Regression ---")
for res in (poly2, poly3):
    print(f"Degree {res['degree']}: Train R²={res['r2_train']:.4f}, Test R²={res['r2_test']:.4f}, CV mean R²={res['cv_mean']:.4f}")

# -----------------------
# 4) Regularization: Ridge and Lasso (scale features first)
# -----------------------
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge = Ridge(alpha=10, random_state=RANDOM_STATE)
ridge.fit(X_train_scaled, y_train)
y_train_ridge = ridge.predict(X_train_scaled)
y_test_ridge = ridge.predict(X_test_scaled)
r2_train_ridge = r2_score(y_train, y_train_ridge)
r2_test_ridge = r2_score(y_test, y_test_ridge)
cv_ridge = cross_val_score(ridge, scaler.transform(X_imp), y, cv=cv, scoring="r2")

lasso = Lasso(alpha=1000, max_iter=10000, random_state=RANDOM_STATE)
lasso.fit(X_train_scaled, y_train)
y_train_lasso = lasso.predict(X_train_scaled)
y_test_lasso = lasso.predict(X_test_scaled)
r2_train_lasso = r2_score(y_train, y_train_lasso)
r2_test_lasso = r2_score(y_test, y_test_lasso)
cv_lasso = cross_val_score(lasso, scaler.transform(X_imp), y, cv=cv, scoring="r2")

# -----------------------
# Results table
# -----------------------
results = pd.DataFrame([
    {"Model": "Linear", "Train R2": r2_train_lin, "Test R2": r2_test_lin, "CV mean R2": cv_scores_lin.mean()},
    {"Model": "Poly(2)", "Train R2": poly2["r2_train"], "Test R2": poly2["r2_test"], "CV mean R2": poly2["cv_mean"]},
    {"Model": "Poly(3)", "Train R2": poly3["r2_train"], "Test R2": poly3["r2_test"], "CV mean R2": poly3["cv_mean"]},
    {"Model": "Ridge(alpha=10)", "Train R2": r2_train_ridge, "Test R2": r2_test_ridge, "CV mean R2": cv_ridge.mean()},
    {"Model": "Lasso(alpha=1000)", "Train R2": r2_train_lasso, "Test R2": r2_test_lasso, "CV mean R2": cv_lasso.mean()},
])
print("\n=== Summary Results ===")
print(results.round(4))

# -----------------------
# 5) Overfitting analysis: degrees 1..5 (train/test MSE)
# -----------------------
degrees = list(range(1, 6))
train_errors = []
test_errors = []

for d in degrees:
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=d, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lin", LinearRegression())
    ])
    pipe.fit(X_train, y_train)
    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    train_errors.append(train_mse)
    test_errors.append(test_mse)

plt.figure(figsize=(8,5))
plt.plot(degrees, train_errors, label="Train MSE", marker="o")
plt.plot(degrees, test_errors, label="Test MSE", marker="o")
plt.xlabel("Polynomial Degree")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Overfitting Analysis (Train vs Test MSE)")
plt.legend()
plt.grid(True)
plt.show()

# detect degree where test error starts increasing
inc_points = []
for i in range(1, len(test_errors)):
    if test_errors[i] > test_errors[i-1]:
        inc_points.append(degrees[i])
first_increase = inc_points[0] if inc_points else None
if first_increase:
    print(f"\nTest MSE starts increasing at degree = {first_increase} → sign of overfitting.")
else:
    print("\nTest MSE did not increase for degrees 1..5 (no clear overfitting detected in this range).")

# -----------------------
# 6) Final metrics for best model selection (choose by CV mean R2)
# -----------------------
best_row = results.loc[results["CV mean R2"].idxmax()]
print("\nBest model by CV mean R²:", best_row["Model"])

# compute MAE, MSE for best model explicitly
best_name = best_row["Model"]
if best_name == "Linear":
    pred_best_test = y_test_pred_lin
    pred_best_train = y_train_pred_lin
elif best_name == "Poly(2)":
    pred_best_test = poly2["model"].predict(X_test)
    pred_best_train = poly2["model"].predict(X_train)
elif best_name == "Poly(3)":
    pred_best_test = poly3["model"].predict(X_test)
    pred_best_train = poly3["model"].predict(X_train)
elif best_name == "Ridge(alpha=10)":
    pred_best_test = ridge.predict(X_test_scaled)
    pred_best_train = ridge.predict(X_train_scaled)
else:  # Lasso
    pred_best_test = lasso.predict(X_test_scaled)
    pred_best_train = lasso.predict(X_train_scaled)

print("\nBest model test metrics:")
print("MAE:", mean_absolute_error(y_test, pred_best_test))
print("MSE:", mean_squared_error(y_test, pred_best_test))
print("R2 :", r2_score(y_test, pred_best_test))

# -----------------------
# 7) Quick user prediction example
# -----------------------
def predict_income(model_name, likes=None):
    pass  # placeholder

# Example prediction from Linear model
example = {
    "Age": 30,
    "EducationLevel": 4,
    "Experience_years": 6,
    "WeeklyHours": 40,
    "CityCostIndex": 5
}
example_df = pd.DataFrame([example])
example_df_imp = pd.DataFrame(imputer.transform(example_df), columns=example_df.columns)

if best_name in ["Linear"]:
    pred_example = lin.predict(example_df_imp)[0]
elif best_name.startswith("Poly(2)"):
    pred_example = poly2["model"].predict(example_df_imp)[0]
elif best_name.startswith("Poly(3)"):
    pred_example = poly3["model"].predict(example_df_imp)[0]
elif best_name.startswith("Ridge"):
    pred_example = ridge.predict(scaler.transform(example_df_imp))[0]
else:
    pred_example = lasso.predict(scaler.transform(example_df_imp))[0]

print("\nExample prediction (Age=30, Edu=4, Exp=6, Weekly=40, CityIdx=5):", round(pred_example,2))
