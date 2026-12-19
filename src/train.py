"""Car price prediction: preprocessing, feature engineering, model comparison.

Expects data/CarPrice_Assignment.csv (Kaggle 'Car Price Prediction', 205 cars).

Usage: python src/train.py [--data data/CarPrice_Assignment.csv]
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports"
BRAND_FIX = {"maxda": "mazda", "porcshce": "porsche", "toyouta": "toyota",
             "vokswagen": "volkswagen", "vw": "volkswagen"}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    # Feature engineering: brand from the CarName text, fix known typos
    df["brand"] = (df["CarName"].str.split().str[0].str.lower().replace(BRAND_FIX))
    df["power_to_weight"] = df["horsepower"] / df["curbweight"]
    df["avg_mpg"] = (df["citympg"] + df["highwaympg"]) / 2
    df = df.drop(columns=[c for c in ["car_ID", "CarName"] if c in df.columns])
    return df.drop_duplicates().dropna()


def main(path: Path) -> None:
    OUT.mkdir(exist_ok=True)
    df = load(path)
    print("Shape:", df.shape)
    print("Price: mean {:.0f}, min {:.0f}, max {:.0f}".format(
        df.price.mean(), df.price.min(), df.price.max()))

    # EDA plots
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    df["price"].hist(bins=25, ax=axes[0], color="#3b6ea5")
    axes[0].set_title("Price distribution")
    axes[1].scatter(df["horsepower"], df["price"], s=14, alpha=0.7)
    axes[1].set_title("Horsepower vs price")
    axes[2].scatter(df["enginesize"], df["price"], s=14, alpha=0.7)
    axes[2].set_title("Engine size vs price")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=140)
    plt.close(fig)
    corr = df.corr(numeric_only=True)["price"].drop("price").sort_values()
    corr.tail(10).plot.barh(figsize=(6, 4), color="#6aa84f")
    plt.title("Top numeric correlations with price")
    plt.tight_layout()
    plt.savefig(OUT / "correlations.png", dpi=140)
    plt.close()

    X, y = df.drop(columns=["price"]), df["price"]
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    prep = lambda: ColumnTransformer([("num", StandardScaler(), num),
                                      ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=3.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    pipes, rows = {}, []
    for name, m in models.items():
        pipe = Pipeline([("prep", prep()), ("model", m)])
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        p = pipe.predict(X_test)
        rows.append({"model": name, "cv_r2": round(cv, 4), "test_r2": round(r2_score(y_test, p), 4),
                     "mae": round(mean_absolute_error(y_test, p), 1),
                     "rmse": round(float(np.sqrt(mean_squared_error(y_test, p))), 1)})
        pipes[name] = pipe
    res = pd.DataFrame(rows).sort_values("cv_r2", ascending=False)
    res.to_csv(OUT / "metrics.csv", index=False)
    print("\n", res.to_string(index=False))

    best_name = res.iloc[0]["model"]
    best = pipes[best_name]
    print("\nBest model (by cross-validation):", best_name)

    p = best.predict(X_test)
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, p, alpha=0.7)
    lim = [min(y_test.min(), p.min()), max(y_test.max(), p.max())]
    plt.plot(lim, lim, "r--")
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title(f"Actual vs predicted - {best_name}")
    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png", dpi=140)
    plt.close()

    imp = permutation_importance(best, X_test, y_test, scoring="r2", n_repeats=10,
                                 random_state=42, n_jobs=-1)
    s = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
    s.sort_values(ascending=False).round(4).to_csv(OUT / "feature_importance.csv", header=["importance"])
    s.tail(10).plot.barh(figsize=(7, 4.5), color="#3b6ea5")
    plt.xlabel("Drop in R2 when feature is shuffled")
    plt.title("What drives car price?")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=140)
    plt.close()
    print("\nTop drivers:", ", ".join(s.sort_values(ascending=False).head(5).index))

    best.fit(X, y)
    joblib.dump(best, OUT / "car_price_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "CarPrice_Assignment.csv"))
    main(Path(ap.parse_args().data))
