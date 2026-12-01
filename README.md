# Machine Learning Trading Signals | Historical Backtest

Did machine learning improve on simple trading rules in this historical market dataset? I built a Python backtest that compares buy and hold, a moving-average crossover, logistic regression, and a support vector machine. **Buy and hold led the common holdout at 45.29% after modeled costs. Both classifiers stayed in cash.**

[Verification script](analysis/verify.py) · [Market data](Starter_Code/Resources/emerging_markets_ohlcv.csv) · [Original notebook](Starter_Code/machine_learning_trading_bot.ipynb) · [Tuned notebook](Starter_Code/tuned_machine_learning_trading_bot.ipynb)

## What I built

The original notebooks combined moving-average features with scikit-learn classifiers and explored different training periods and lookback windows. The commented verification script uses pandas, scikit-learn, and Matplotlib to compare four fixed approaches on one chronological holdout.

## What I found

### Buy and hold led on the common holdout

| Approach | Gross return | Return after modeled costs | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Buy and hold | 45.58% | **45.29%** | 50.00% |
| Moving-average crossover | 42.93% | 38.98% | 50.68% |
| Logistic regression | 0.00% | 0.00% | 50.00% |
| Support vector machine | 0.00% | 0.00% | 50.00% |

![Equity after modeled costs on the historical holdout](charts/holdout-equity.svg)

### Modeled costs reduced the crossover's return by 3.95 percentage points

The simulation charges 0.10% when entering or leaving a position, including a final exit where applicable.

![Gross and net returns on the same holdout](charts/trading-costs.svg)

### Neither classifier distinguished direction at its default threshold

Both models chose cash throughout the holdout. Their 50% balanced accuracy reflects a constant prediction. Balanced accuracy gives equal weight to correct calls for up and non-up observations.

![Balanced directional accuracy by strategy](charts/direction-accuracy.svg)

## How I verified it

- Used **2,954 training observations** and **1,267 held-out observations** from October 2018 to January 2021, with a one-row gap at the split. All strategies were evaluated on the same holdout.
- Used the 4- and 100-observation moving averages available before the modeled execution close. The data is irregularly spaced, so these windows count observations. Feature scaling was fitted on training data.
- Recomputed long-or-cash returns with the same cost assumptions. Original notebook variants used different lookbacks and training cutoffs. Their saved charts remain available as records of those experiments.
- This simulation uses one dataset, one holdout, and a fixed transaction cost. It does not model bid–ask spreads, slippage, or trading capacity.

```bash
python -m pip install pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8
python analysis/verify.py
```

## What action it supports

Use the backtest to decide whether a more complex signal merits further study. Compare it with simple baselines across multiple chronological windows, and check how often it trades and how sensitive the results are to execution assumptions.

[All original notebook charts](Images/)
