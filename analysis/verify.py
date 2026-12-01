"""Compare historical trading signals on a common chronological holdout."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
COST = 0.001


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / filename, metadata={"Date": None})
    plt.close(fig)


def main():
    raw = pd.read_csv(ROOT / "Starter_Code/Resources/emerging_markets_ohlcv.csv")
    raw["date"] = pd.to_datetime(raw["date"], format="%m/%d/%y %H:%M")
    close = raw.set_index("date")["close"].sort_index()
    assert close.index.is_unique and close.gt(0).all()
    returns = close.pct_change()
    # Use information through two closes ago. Enter at the following close,
    # then measure the return from that execution close to the next close.
    features = pd.DataFrame({
        "fast": close.rolling(4).mean(),
        "slow": close.rolling(100).mean(),
    }).shift(2).dropna()
    aligned = returns.loc[features.index]
    split = int(len(features) * 0.7)
    # Leave a one-row gap so the last training label is known before
    # the first test signal is calculated.
    x_train, x_test = features.iloc[:split - 1], features.iloc[split:]
    y_train, y_test = aligned.loc[x_train.index].gt(0), aligned.loc[x_test.index].gt(0)
    positions = {
        "Buy and hold": pd.Series(1, index=x_test.index),
        "SMA crossover": x_test["fast"].gt(x_test["slow"]).astype(int),
    }
    for name, estimator in {"Logistic regression": LogisticRegression(),
                            "SVM": SVC()}.items():
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(x_train, y_train)
        positions[name] = pd.Series(model.predict(x_test), index=x_test.index).astype(int)

    print(f"Train: {len(x_train):,}; test: {len(x_test):,} ({x_test.index.min()} to {x_test.index.max()})")
    equity, summary = {}, {}
    for name, position in positions.items():
        gross = position * aligned.loc[x_test.index]
        # Start flat, charge each move between cash and long, and charge
        # a final exit if the strategy still holds the asset.
        turnover = position.diff().abs().fillna(position.iloc[0])
        net = (1 + gross) * (1 - COST * turnover)
        net.iloc[-1] *= 1 - COST * position.iloc[-1]
        equity[name] = net.cumprod()
        gross_total = (1 + gross).prod() - 1
        net_total = equity[name].iloc[-1] - 1
        score = balanced_accuracy_score(y_test, position)
        summary[name] = (gross_total, net_total, score)
        print(f"{name}: gross={gross_total:.4%}; net={net_total:.4%}; "
              f"balanced accuracy={score:.4f}; switches={turnover.sum():.0f}")

    (ROOT / "charts").mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "historical-strategies", "svg.fonttype": "none"})
    # Plot weekly snapshots of equity compounded at the original observation frequency.
    fig, ax = plt.subplots(figsize=(8, 3.5))
    pd.DataFrame(equity).resample("W").last().dropna().plot(ax=ax)
    ax.set(title="Holdout equity after modeled costs", ylabel="Value of 1 starting unit", xlabel="")
    save(fig, "holdout-equity.svg")

    fig, ax = plt.subplots(figsize=(7, 3.1))
    pd.DataFrame.from_dict(summary, orient="index", columns=["Gross", "Net", "Score"])[
        ["Gross", "Net"]].mul(100).plot.barh(ax=ax, color=["#8193a0", "#28647e"])
    ax.set(title="Holdout returns before and after modeled costs", xlabel="Cumulative return (%)")
    save(fig, "trading-costs.svg")

    fig, ax = plt.subplots(figsize=(7, 3.1))
    bars = ax.barh(list(summary), [100 * x[2] for x in summary.values()], color="#28647e")
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.axvline(50, color="#8193a0", linestyle="--")
    ax.set(title="Direction classification on held-out observations",
           xlabel="Balanced accuracy (%)", xlim=(0, 100))
    save(fig, "direction-accuracy.svg")


if __name__ == "__main__":
    main()
