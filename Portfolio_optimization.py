"""
PORTFOLIO OPTIMIZATION PROJECT

- Markowitz Mean-Variance Optimization
- Maximum Sharpe Portfolio
- Minimum Variance Portfolio
- Efficient Frontier
- Rolling Out-of-Sample Optimization
- Equal Weight Benchmark
- Turnover
- Transaction Costs
- Portfolio Weight Evolution
"""

# =====================================================
# 1. IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

from scipy.optimize import minimize


np.random.seed(42)


# =====================================================
# 2. SETTINGS
# =====================================================

tickers = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "JPM",
    "XOM",
    "JNJ",
    "PG"
]

start_date = "2020-01-01"
end_date = "2025-01-01"

risk_free = 0.02

trading_days = 252

# Rolling estimation window
window = 252

# Rebalance approximately monthly
rebalance_frequency = 21

# Example:
# 0.001 = 0.10% transaction cost
transaction_cost = 0.001


# =====================================================
# 3. DOWNLOAD DATA
# =====================================================

prices = yf.download(
    tickers,
    start=start_date,
    end=end_date,
    auto_adjust=True
)["Close"]

returns = (
    prices
    .pct_change()
    .dropna()
)


print("\nPRICES")
print(prices.head())

print("\nRETURNS")
print(returns.head())


# =====================================================
# 4. SAVE DATA TO EXCEL
# =====================================================

with pd.ExcelWriter(
    "portfolio_data.xlsx",
    engine="openpyxl"
) as writer:

    prices.to_excel(
        writer,
        sheet_name="Prices"
    )

    returns.to_excel(
        writer,
        sheet_name="Returns"
    )


print(
    "\nExcel created: portfolio_data.xlsx"
)


# =====================================================
# 5. PORTFOLIO FUNCTIONS
# =====================================================

def portfolio_return(
    weights,
    mean_returns
):

    return np.sum(
        weights * mean_returns
    )


def portfolio_variance(
    weights,
    cov_matrix
):

    return (
        weights.T
        @ cov_matrix
        @ weights
    )


def portfolio_volatility(
    weights,
    cov_matrix
):

    return np.sqrt(
        portfolio_variance(
            weights,
            cov_matrix
        )
    )


def portfolio_sharpe(
    weights,
    mean_returns,
    cov_matrix,
    risk_free
):

    ret = portfolio_return(
        weights,
        mean_returns
    )

    vol = portfolio_volatility(
        weights,
        cov_matrix
    )

    return (
        ret - risk_free
    ) / vol


def negative_sharpe(
    weights,
    mean_returns,
    cov_matrix,
    risk_free
):

    return -portfolio_sharpe(
        weights,
        mean_returns,
        cov_matrix,
        risk_free
    )


# =====================================================
# 6. OPTIMIZATION FUNCTIONS
# =====================================================

def optimize_max_sharpe(
    mean_returns,
    cov_matrix,
    risk_free
):

    n_assets = len(mean_returns)

    weights0 = np.repeat(
        1 / n_assets,
        n_assets
    )

    bounds = tuple(
        (0, 1)
        for _ in range(n_assets)
    )

    constraints = (
        {
            "type": "eq",
            "fun": lambda w:
            np.sum(w) - 1
        },
    )

    result = minimize(
        negative_sharpe,
        weights0,
        args=(
            mean_returns,
            cov_matrix,
            risk_free
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if result.success:

        return result.x

    else:

        print(
            "Max Sharpe optimization failed:",
            result.message
        )

        return weights0


def optimize_min_variance(
    cov_matrix
):

    n_assets = len(cov_matrix)

    weights0 = np.repeat(
        1 / n_assets,
        n_assets
    )

    bounds = tuple(
        (0, 1)
        for _ in range(n_assets)
    )

    constraints = (
        {
            "type": "eq",
            "fun": lambda w:
            np.sum(w) - 1
        },
    )

    result = minimize(
        portfolio_variance,
        weights0,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if result.success:

        return result.x

    else:

        print(
            "Min Variance optimization failed:",
            result.message
        )

        return weights0


# =====================================================
# 7. FULL-SAMPLE MEAN AND COVARIANCE
# =====================================================

mean_returns = (
    returns.mean()
    * trading_days
)

cov_matrix = (
    returns.cov()
    * trading_days
)


# =====================================================
# 8. STATIC MAX SHARPE PORTFOLIO
# =====================================================

max_sharpe_weights = (
    optimize_max_sharpe(
        mean_returns,
        cov_matrix,
        risk_free
    )
)

max_sharpe_return = (
    portfolio_return(
        max_sharpe_weights,
        mean_returns
    )
)

max_sharpe_vol = (
    portfolio_volatility(
        max_sharpe_weights,
        cov_matrix
    )
)

max_sharpe_ratio = (
    portfolio_sharpe(
        max_sharpe_weights,
        mean_returns,
        cov_matrix,
        risk_free
    )
)


print(
    "\nSTATIC MAX SHARPE WEIGHTS"
)

print(
    pd.Series(
        max_sharpe_weights,
        index=returns.columns
    )
)

print(
    "\nExpected Return:",
    f"{max_sharpe_return:.2%}"
)

print(
    "Volatility:",
    f"{max_sharpe_vol:.2%}"
)

print(
    "Sharpe Ratio:",
    round(max_sharpe_ratio, 3)
)


# =====================================================
# 9. STATIC MINIMUM VARIANCE PORTFOLIO
# =====================================================

minvar_weights = (
    optimize_min_variance(
        cov_matrix
    )
)

minvar_return = (
    portfolio_return(
        minvar_weights,
        mean_returns
    )
)

minvar_vol = (
    portfolio_volatility(
        minvar_weights,
        cov_matrix
    )
)

minvar_sharpe = (
    portfolio_sharpe(
        minvar_weights,
        mean_returns,
        cov_matrix,
        risk_free
    )
)


print(
    "\nSTATIC MINIMUM VARIANCE WEIGHTS"
)

print(
    pd.Series(
        minvar_weights,
        index=returns.columns
    )
)

print(
    "\nExpected Return:",
    f"{minvar_return:.2%}"
)

print(
    "Volatility:",
    f"{minvar_vol:.2%}"
)

print(
    "Sharpe Ratio:",
    round(minvar_sharpe, 3)
)



# =====================================================
# 11. EFFICIENT FRONTIER
# =====================================================
n_assets = len(
    returns.columns
)


frontier_returns = np.linspace(
    mean_returns.min(),
    mean_returns.max(),
    60
)

frontier_volatility = []
valid_frontier_returns = []


for target_return in frontier_returns:

    weights0 = np.repeat(
        1 / n_assets,
        n_assets
    )

    bounds = tuple(
        (0, 1)
        for _ in range(n_assets)
    )

    constraints = (

        {
            "type": "eq",
            "fun": lambda w:
            np.sum(w) - 1
        },

        {
            "type": "eq",
            "fun":
            lambda w,
            target=target_return:
            portfolio_return(
                w,
                mean_returns
            )
            - target
        }

    )

    result = minimize(
        portfolio_variance,
        weights0,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if result.success:

        vol = (
            portfolio_volatility(
                result.x,
                cov_matrix
            )
        )

        frontier_volatility.append(
            vol
        )

        valid_frontier_returns.append(
            target_return
        )


# =====================================================
# 12. PLOT EFFICIENT FRONTIER
# =====================================================

plt.figure(
    figsize=(12, 7)
)



plt.plot(
    frontier_volatility,
    valid_frontier_returns,
    linewidth=3,
    label="Efficient Frontier"
)

plt.scatter(
    max_sharpe_vol,
    max_sharpe_return,
    marker="*",
    s=250,
    label="Maximum Sharpe"
)

plt.scatter(
    minvar_vol,
    minvar_return,
    marker="X",
    s=150,
    label="Minimum Variance"
)

plt.xlabel(
    "Annual Volatility"
)

plt.ylabel(
    "Annual Expected Return"
)

plt.title(
    "Markowitz Efficient Frontier"
)

plt.grid(True)

plt.legend()

plt.show()


# =====================================================
# 13. HOLDING PERIOD SIMULATION
# =====================================================

def simulate_holding_period(
    period_returns,
    initial_weights
):

    """
    Simulates a buy-and-hold portfolio
    between rebalancing dates.

    Portfolio weights are allowed
    to drift with asset returns.
    """

    asset_values = (
        initial_weights.copy()
    )

    portfolio_returns = []

    for _, daily_returns in (
        period_returns.iterrows()
    ):

        value_before = (
            asset_values.sum()
        )

        asset_values = (
            asset_values
            *
            (1 + daily_returns.values)
        )

        value_after = (
            asset_values.sum()
        )

        daily_portfolio_return = (
            value_after
            /
            value_before
            - 1
        )

        portfolio_returns.append(
            daily_portfolio_return
        )

    final_weights = (
        asset_values
        /
        asset_values.sum()
    )

    portfolio_returns = pd.Series(
        portfolio_returns,
        index=period_returns.index
    )

    return (
        portfolio_returns,
        final_weights
    )


# =====================================================
# 14. TURNOVER FUNCTION
# =====================================================

def calculate_turnover(
    old_weights,
    new_weights
):

    """
    Fraction of the portfolio traded.

    0.5 avoids double counting
    buys and sells.
    """

    return (
        0.5
        *
        np.sum(
            np.abs(
                new_weights
                -
                old_weights
            )
        )
    )


# =====================================================
# 15. ROLLING STORAGE
# =====================================================

strategy_names = [
    "Max Sharpe",
    "Min Variance",
    "Equal Weight"
]

return_history = {
    strategy: []
    for strategy
    in strategy_names
}

turnover_history = {
    strategy: []
    for strategy
    in strategy_names
}

weights_history = {
    strategy: []
    for strategy
    in strategy_names
}

current_weights = {
    strategy: None
    for strategy
    in strategy_names
}


# =====================================================
# 16. ROLLING OUT-OF-SAMPLE OPTIMIZATION
# =====================================================

for start in range(
    window,
    len(returns),
    rebalance_frequency
):

    # -----------------------------------------
    # TRAINING DATA
    # -----------------------------------------

    train_window = (
        returns.iloc[
            start - window:
            start
        ]
    )

    mean_ret = (
        train_window.mean()
        * trading_days
    )

    cov_mat = (
        train_window.cov()
        * trading_days
    )

    # -----------------------------------------
    # TARGET PORTFOLIO WEIGHTS
    # -----------------------------------------

    sharpe_target = (
        optimize_max_sharpe(
            mean_ret,
            cov_mat,
            risk_free
        )
    )

    minvar_target = (
        optimize_min_variance(
            cov_mat
        )
    )

    equal_target = np.repeat(
        1 / n_assets,
        n_assets
    )

    targets = {

        "Max Sharpe":
        sharpe_target,

        "Min Variance":
        minvar_target,

        "Equal Weight":
        equal_target
    }

    # -----------------------------------------
    # FUTURE OUT-OF-SAMPLE PERIOD
    # -----------------------------------------

    future_returns = (
        returns.iloc[
            start:
            min(
                start
                + rebalance_frequency,
                len(returns)
            )
        ]
    )

    if len(
        future_returns
    ) == 0:

        continue

    # -----------------------------------------
    # RUN EACH STRATEGY
    # -----------------------------------------

    for strategy in strategy_names:

        target_weights = (
            targets[strategy]
        )

        # First investment:
        # do not count initial allocation
        # as turnover.
        if (
            current_weights[
                strategy
            ]
            is None
        ):

            turnover = 0

        else:

            turnover = (
                calculate_turnover(
                    current_weights[
                        strategy
                    ],
                    target_weights
                )
            )

        turnover_history[
            strategy
        ].append(
            turnover
        )

        # Save target weights
        weights_history[
            strategy
        ].append(

            pd.Series(
                target_weights,
                index=returns.columns,
                name=returns.index[
                    start
                ]
            )

        )

        # -------------------------------------
        # TRANSACTION COST
        # -------------------------------------

        cost = (
            transaction_cost
            *
            turnover
        )

        # -------------------------------------
        # HOLD PORTFOLIO
        # -------------------------------------

        (
            strategy_returns,
            final_weights
        ) = simulate_holding_period(

            future_returns,
            target_weights

        )

        # -------------------------------------
        # APPLY TRANSACTION COST
        # -------------------------------------

        if (
            len(
                strategy_returns
            ) > 0
        ):

            first_date = (
                strategy_returns.index[
                    0
                ]
            )

            first_return = (
                strategy_returns.loc[
                    first_date
                ]
            )

            strategy_returns.loc[
                first_date
            ] = (
                (1 - cost)
                *
                (1 + first_return)
                - 1
            )

        # -------------------------------------
        # SAVE RETURNS
        # -------------------------------------

        return_history[
            strategy
        ].append(
            strategy_returns
        )

        # Drifted weights become current
        # weights before next rebalance
        current_weights[
            strategy
        ] = final_weights


# =====================================================
# 17. CREATE RETURN SERIES
# =====================================================

strategy_returns = {}

for strategy in strategy_names:

    strategy_returns[
        strategy
    ] = pd.concat(
        return_history[
            strategy
        ]
    )


portfolio_returns = pd.DataFrame(
    strategy_returns
)


# =====================================================
# 18. PERFORMANCE FUNCTION
# =====================================================

def performance_stats(
    series
):

    n_days = len(
        series
    )

    cumulative = (
        1 + series
    ).cumprod()

    total_growth = (
        cumulative.iloc[-1]
    )

    cagr = (
        total_growth
        **
        (
            trading_days
            /
            n_days
        )
        - 1
    )

    annual_volatility = (
        series.std()
        *
        np.sqrt(
            trading_days
        )
    )

    annual_mean_return = (
        series.mean()
        *
        trading_days
    )

    sharpe_ratio = (
        annual_mean_return
        -
        risk_free
    ) / annual_volatility

    running_max = (
        cumulative.cummax()
    )

    drawdown = (
        cumulative
        /
        running_max
        - 1
    )

    max_drawdown = (
        drawdown.min()
    )

    return pd.Series({

        "CAGR":
        cagr,

        "Annual Mean Return":
        annual_mean_return,

        "Annual Volatility":
        annual_volatility,

        "Sharpe Ratio":
        sharpe_ratio,

        "Max Drawdown":
        max_drawdown
    })


# =====================================================
# 19. PERFORMANCE COMPARISON
# =====================================================

performance = pd.DataFrame({

    strategy:
    performance_stats(
        portfolio_returns[
            strategy
        ]
    )

    for strategy
    in strategy_names

})


print(
    "\nROLLING OUT-OF-SAMPLE PERFORMANCE"
)

print(
    performance
)


# =====================================================
# 20. TURNOVER ANALYSIS
# =====================================================

turnover_summary = pd.DataFrame({

    strategy: {

        "Average Turnover":
        np.mean(
            turnover_history[
                strategy
            ]
        ),

        "Median Turnover":
        np.median(
            turnover_history[
                strategy
            ]
        ),

        "Total Turnover":
        np.sum(
            turnover_history[
                strategy
            ]
        )

    }

    for strategy
    in strategy_names

})


print(
    "\nTURNOVER COMPARISON"
)

print(
    turnover_summary
)


# =====================================================
# 21. CUMULATIVE PERFORMANCE
# =====================================================

cumulative_returns = (
    1
    +
    portfolio_returns
).cumprod()


plt.figure(
    figsize=(14, 7)
)

for strategy in strategy_names:

    plt.plot(
        cumulative_returns.index,
        cumulative_returns[
            strategy
        ],
        label=strategy,
        linewidth=2
    )


plt.title(
    "Rolling Out-of-Sample Portfolio Performance"
)

plt.ylabel(
    "Growth of $1"
)

plt.xlabel(
    "Date"
)

plt.grid(True)

plt.legend()

plt.show()


# =====================================================
# 22. DRAWDOWN
# =====================================================

drawdowns = (
    cumulative_returns
    /
    cumulative_returns.cummax()
    - 1
)


plt.figure(
    figsize=(14, 7)
)

for strategy in strategy_names:

    plt.plot(
        drawdowns.index,
        drawdowns[
            strategy
        ],
        label=strategy
    )


plt.title(
    "Portfolio Drawdowns"
)

plt.ylabel(
    "Drawdown"
)

plt.xlabel(
    "Date"
)

plt.grid(True)

plt.legend()

plt.show()


# =====================================================
# 23. WEIGHT HISTORY DATAFRAMES
# =====================================================

sharpe_weights_df = pd.DataFrame(
    weights_history[
        "Max Sharpe"
    ]
)

minvar_weights_df = pd.DataFrame(
    weights_history[
        "Min Variance"
    ]
)

equal_weights_df = pd.DataFrame(
    weights_history[
        "Equal Weight"
    ]
)


# =====================================================
# 24. MAX SHARPE WEIGHT EVOLUTION
# =====================================================

sharpe_weights_df.plot(
    figsize=(14, 7)
)

plt.title(
    "Rolling Maximum Sharpe Weights"
)

plt.ylabel(
    "Portfolio Weight"
)

plt.xlabel(
    "Rebalancing Date"
)

plt.grid(True)

plt.legend(
    bbox_to_anchor=(
        1.05,
        1
    ),
    loc="upper left"
)

plt.tight_layout()

plt.show()


# =====================================================
# 25. MINIMUM VARIANCE WEIGHT EVOLUTION
# =====================================================

minvar_weights_df.plot(
    figsize=(14, 7)
)

plt.title(
    "Rolling Minimum Variance Weights"
)

plt.ylabel(
    "Portfolio Weight"
)

plt.xlabel(
    "Rebalancing Date"
)

plt.grid(True)

plt.legend(
    bbox_to_anchor=(
        1.05,
        1
    ),
    loc="upper left"
)

plt.tight_layout()

plt.show()


# =====================================================
# 26. FINAL PORTFOLIO WEIGHTS
# =====================================================

print(
    "\nLATEST MAX SHARPE WEIGHTS"
)

print(
    sharpe_weights_df
    .tail(1)
    .T
)


print(
    "\nLATEST MINIMUM VARIANCE WEIGHTS"
)

print(
    minvar_weights_df
    .tail(1)
    .T
)


# =====================================================
# 27. FINAL SUMMARY
# =====================================================

print(
    "\n=========================================="
)

print(
    "PORTFOLIO OPTIMIZATION COMPLETE"
)

print(
    "=========================================="
)

print(
    "\nStrategies compared:"
)

print(
    "- Maximum Sharpe"
)

print(
    "- Minimum Variance"
)

print(
    "- Equal Weight"
)

print(
    "\nRolling window:",
    window,
    "trading days"
)

print(
    "Rebalancing frequency:",
    rebalance_frequency,
    "trading days"
)

print(
    "Transaction cost:",
    f"{transaction_cost:.2%}"
)