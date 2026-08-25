# Machine-Learning-Enhanced Portfolio Optimization

A rolling out-of-sample portfolio allocation project combining traditional Markowitz mean-variance optimization with machine-learning forecasts of expected equity returns.

The project compares traditional portfolio strategies with Ridge Regression, XGBoost, and a Neural Network while accounting for rebalancing, portfolio-weight drift, turnover, and transaction costs.

The main research question is:

> Can machine-learning estimates of expected returns improve portfolio allocation relative to traditional historical estimates?

## Investment Universe

The project uses 10 large US equities:

* AAPL
* MSFT
* NVDA
* AMZN
* GOOGL
* META
* JPM
* XOM
* JNJ
* PG

Adjusted daily prices are downloaded from Yahoo Finance from 2020-01-01 to 2025-01-01.

## Part I: Traditional Markowitz Optimization

The traditional script implements:

* Maximum-Sharpe portfolio
* Minimum-Variance portfolio
* Equal-Weight benchmark
* Long-only efficient frontier

Expected portfolio return is:

$$
E\[R\_p] = w^\\top \\mu
$$

Portfolio variance is:

$$
\\sigma\_p^2 = w^\\top \\Sigma w
$$

The Maximum-Sharpe portfolio maximizes:

$$
\\frac{w^\\top \\mu - r\_f}{\\sqrt{w^\\top \\Sigma w}}
$$

subject to:

$$
\\sum\_i w\_i = 1
$$

and:

$$
0 \\leq w\_i \\leq 1
$$

Optimization is performed with SLSQP.

## Rolling Out-of-Sample Portfolio Test

At each rebalance date:

1. The previous 252 trading days are used as the estimation window.
2. Portfolio inputs are estimated using only information available at that date.
3. New target weights are calculated.
4. The portfolio is held for the next 21 trading days.
5. Portfolio weights are allowed to drift with realized asset returns.
6. The portfolio is rebalanced again.

This creates a chronological out-of-sample test.

## Portfolio Weight Drift

Weights are not artificially kept constant between rebalance dates. After each day, asset weights change naturally according to relative asset performance.

## Turnover and Transaction Costs

Turnover is calculated as:

$$
Turnover\_t = \\frac{1}{2}\\sum\_i |w\_{i,t}^{target} - w\_{i,t}^{current}|
$$

The project assumes a proportional transaction cost of 0.10% of turnover at each rebalance. The cost is deducted directly from portfolio performance.

## Part II: Machine-Learning Expected Returns

The ML extension keeps the same portfolio optimizer and risk model but changes the expected-return estimation step.

Three models are used:

* Ridge Regression
* XGBoost
* Feed-forward Neural Network

Each model predicts the next 21-trading-day return for each asset.

The prediction target is:

$$
y\_{i,t} = \\frac{P\_{i,t+21}}{P\_{i,t}} - 1
$$

The predicted returns are then used as the expected-return vector inside the same Maximum-Sharpe optimizer.

## Features

The feature set contains 10 market-based predictors.

### Returns and Momentum

* 1-day return
* 5-day momentum
* 21-day momentum
* 63-day momentum

### Volatility

* 5-day volatility
* 21-day volatility
* 63-day volatility

### Trend

* distance from the 20-day moving average
* distance from the 50-day moving average

### Drawdown

* 63-day drawdown from the rolling high

## ML Models

### Ridge Regression

Ridge provides a regularized linear benchmark. Standardization is applied before estimation. The L2 penalty helps stabilize coefficients when predictors are correlated and noisy.

### XGBoost

XGBoost provides a nonlinear tree-based alternative capable of capturing interactions and conditional relationships between the predictors.

### Neural Network

The neural network uses:

```text
10 input features
        ↓
32-neuron hidden layer
        ↓
16-neuron hidden layer
        ↓
1 predicted 21-day return
```

The model uses ReLU activation, Adam optimization, and early stopping.

## Avoiding Look-Ahead Bias

Because the target is a 21-day forward return, an observation dated $t$ cannot be used for training until that future return is fully known.

When a portfolio is formed at date $T$, the ML training data therefore satisfy:

$$
t + 21 \\leq T
$$

Fresh models are created and trained at every rebalance date using only information that would have been available at that time.

## Risk Model

All ML strategies use the same rolling historical covariance matrix. The covariance matrix is estimated from the previous 252 trading days and scaled to the 21-day target horizon.

```text
ML models
   ↓
Expected-return forecasts

Historical covariance
   ↓
Risk model

Expected returns + covariance
   ↓
Markowitz optimizer
   ↓
Portfolio weights
```

## Strategies Compared

|Strategy|Expected Return Model|Risk Model|
|-|-|-|
|Historical Max Sharpe|Historical mean|Rolling covariance|
|Minimum Variance|Not required|Rolling covariance|
|Equal Weight|Not required|None|
|Ridge ML|Ridge forecast|Rolling covariance|
|XGBoost ML|XGBoost forecast|Rolling covariance|
|Neural Network ML|Neural-network forecast|Rolling covariance|

## Performance Metrics

The project evaluates:

* CAGR
* annualized mean return
* annualized volatility
* Sharpe ratio
* maximum drawdown
* average turnover
* median turnover
* total turnover

It also stores model return forecasts, target portfolio weights, daily portfolio returns, and cumulative portfolio returns.

## Visualizations

The traditional and ML scripts produce:

* Markowitz efficient frontier
* cumulative out-of-sample performance
* strategy drawdowns
* rolling Maximum-Sharpe weights
* rolling Minimum-Variance weights
* XGBoost portfolio weights
* Neural Network portfolio weights

## Repository Structure

```text
ml-enhanced-portfolio-optimization/
├── README.md
├── portfolio\_optimization.py
├── ml\_portfolio\_optimization.py 
└── requirements.txt
```

`portfolio\_optimization.py` contains the traditional Markowitz framework.

`ml\_portfolio\_optimization.py` extends the framework with machine-learning forecasts.

## Installation

```bash
pip install -r requirements.txt
```

Suggested `requirements.txt`:

```text
numpy
pandas
matplotlib
scipy
scikit-learn
xgboost
yfinance
openpyxl
```

## Run

Traditional portfolio analysis:

```bash
python portfolio\_optimization.py
```

Machine-learning extension:

```bash
python ml\_portfolio\_optimization.py
```

## Key Takeaways

* Expected-return estimation can be separated from portfolio-risk estimation.
* Machine learning can act as an alpha model while Markowitz optimization controls portfolio construction.
* More complex forecasts can produce much larger allocation changes and turnover.
* Portfolio performance should be evaluated after transaction costs.
* Higher raw returns do not automatically imply better risk-adjusted performance.
* Out-of-sample testing and careful control of look-ahead bias are essential in quantitative investment research.

## Limitations and Possible Extensions

Important limitations include:

* only 10 equities are used;
* the sample begins in 2020;
* transaction costs are simplified;
* bid-ask spreads and market impact are not modeled;
* short selling is not allowed;
* portfolio weights can reach 100% in one asset;
* covariance is estimated with the sample covariance matrix;
* ML hyperparameters are not selected with nested walk-forward validation;
* overlapping 21-day targets reduce the effective number of independent observations.

Possible extensions include covariance shrinkage, factor risk models, maximum position constraints, transaction-cost-aware optimization, larger equity universes, information coefficient analysis, nested walk-forward validation, and volatility targeting.

## Disclaimer

This project is for quantitative finance research and educational purposes only. Historical results do not represent expected future investment performance and nothing in this repository constitutes investment advice.

