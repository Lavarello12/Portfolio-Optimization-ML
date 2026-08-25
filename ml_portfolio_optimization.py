"""
ML-ENHANCED PORTFOLIO OPTIMIZATION PROJECT

Strategies:
- Historical Maximum Sharpe
- Minimum Variance
- Equal Weight
- Ridge ML + Markowitz
- XGBoost ML + Markowitz
- Neural Network ML + Markowitz

Machine Learning:
- Features based on momentum, volatility, moving averages and drawdown
- 21-day forward return prediction
- Rolling out-of-sample training
- No look-ahead bias
- Monthly portfolio rebalancing

Evaluation:
- CAGR
- Annual Mean Return
- Annual Volatility
- Sharpe Ratio
- Maximum Drawdown
- Turnover
- Transaction Costs
"""

# =====================================================
# 1. IMPORT LIBRARIES
# =====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from scipy.optimize import minimize

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from xgboost import XGBRegressor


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

# Historical covariance / baseline window
window = 252

# Rebalance approximately monthly
rebalance_frequency = 21

# ML predicts return over same horizon
target_horizon = rebalance_frequency

# Number of historical feature dates used to train ML
ml_training_window = 252

# Same transaction cost assumption
# as original portfolio project
transaction_cost = 0.001

# Same long-only constraint as original project
max_weight = 1.0


# =====================================================
# 3. MACHINE LEARNING SETTINGS
# =====================================================

RIDGE_ALPHA = 1.0


# -------------------------
# XGBOOST SETTINGS
# -------------------------

XGB_N_ESTIMATORS = 120
XGB_MAX_DEPTH = 3
XGB_LEARNING_RATE = 0.03


# -------------------------
# NEURAL NETWORK SETTINGS
# -------------------------

# Two small hidden layers:
# 32 neurons -> 16 neurons
#
# For only ONE layer use:
#
# NN_HIDDEN_LAYERS = (32,)

NN_HIDDEN_LAYERS = (32, 16)

NN_ALPHA = 0.001

NN_LEARNING_RATE = 0.001

NN_MAX_ITER = 300


# =====================================================
# 4. DOWNLOAD DATA
# =====================================================

prices = yf.download(
    tickers,
    start=start_date,
    end=end_date,
    auto_adjust=True
)["Close"]


prices = (
    prices
    .dropna()
)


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
# 5. SAVE RAW DATA TO EXCEL
# =====================================================

with pd.ExcelWriter(
    "ml_portfolio_data.xlsx",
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
    "\nExcel created: ml_portfolio_data.xlsx"
)


# =====================================================
# 6. FEATURE ENGINEERING
# =====================================================

"""
All features use information available
at or before time t.

The target is:

    P(t+21) / P(t) - 1

Therefore ML attempts to predict
the next monthly return.
"""


feature_frames = []


for ticker in tickers:

    price = prices[ticker]

    ret = price.pct_change()


    features = pd.DataFrame(
        index=prices.index
    )


    # -----------------------------------------
    # SHORT-TERM RETURN
    # -----------------------------------------

    features["Return_1D"] = (
        price.pct_change(1)
    )


    # -----------------------------------------
    # MOMENTUM
    # -----------------------------------------

    features["Momentum_5D"] = (
        price.pct_change(5)
    )

    features["Momentum_21D"] = (
        price.pct_change(21)
    )

    features["Momentum_63D"] = (
        price.pct_change(63)
    )


    # -----------------------------------------
    # VOLATILITY
    # -----------------------------------------

    features["Volatility_5D"] = (
        ret
        .rolling(5)
        .std()
    )

    features["Volatility_21D"] = (
        ret
        .rolling(21)
        .std()
    )

    features["Volatility_63D"] = (
        ret
        .rolling(63)
        .std()
    )


    # -----------------------------------------
    # MOVING AVERAGE DISTANCE
    # -----------------------------------------

    ma_20 = (
        price
        .rolling(20)
        .mean()
    )

    ma_50 = (
        price
        .rolling(50)
        .mean()
    )


    features["MA20_Distance"] = (
        price
        / ma_20
        - 1
    )

    features["MA50_Distance"] = (
        price
        / ma_50
        - 1
    )


    # -----------------------------------------
    # 63-DAY DRAWDOWN
    # -----------------------------------------

    rolling_high = (
        price
        .rolling(63)
        .max()
    )


    features["Drawdown_63D"] = (
        price
        / rolling_high
        - 1
    )


    # -----------------------------------------
    # TARGET:
    # FUTURE 21-DAY RETURN
    # -----------------------------------------

    features["Target"] = (
        price
        .shift(
            -target_horizon
        )
        / price
        - 1
    )


    features["Ticker"] = ticker

    features["Date"] = features.index


    feature_frames.append(
        features
    )


# Combine all stocks into one panel

panel = pd.concat(
    feature_frames,
    ignore_index=True
)


feature_columns = [

    "Return_1D",

    "Momentum_5D",
    "Momentum_21D",
    "Momentum_63D",

    "Volatility_5D",
    "Volatility_21D",
    "Volatility_63D",

    "MA20_Distance",
    "MA50_Distance",

    "Drawdown_63D"
]


print("\nML PANEL DATA")
print(panel.head())


# =====================================================
# 7. PORTFOLIO FUNCTIONS
# =====================================================

def portfolio_return(
    weights,
    expected_returns
):

    return np.sum(
        weights
        *
        expected_returns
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
    expected_returns,
    cov_matrix,
    risk_free_period
):

    ret = portfolio_return(
        weights,
        expected_returns
    )

    vol = portfolio_volatility(
        weights,
        cov_matrix
    )

    if vol == 0:
        return -999

    return (
        ret
        -
        risk_free_period
    ) / vol


def negative_sharpe(
    weights,
    expected_returns,
    cov_matrix,
    risk_free_period
):

    return -portfolio_sharpe(
        weights,
        expected_returns,
        cov_matrix,
        risk_free_period
    )


# =====================================================
# 8. OPTIMIZATION FUNCTIONS
# =====================================================

def optimize_max_sharpe(
    expected_returns,
    cov_matrix,
    risk_free_period
):

    n_assets = len(
        expected_returns
    )


    weights0 = np.repeat(
        1 / n_assets,
        n_assets
    )


    bounds = tuple(
        (0, max_weight)
        for _ in range(n_assets)
    )


    constraints = (

        {
            "type": "eq",

            "fun":
            lambda w:
            np.sum(w) - 1
        },

    )


    result = minimize(

        negative_sharpe,

        weights0,

        args=(
            expected_returns,
            cov_matrix,
            risk_free_period
        ),

        method="SLSQP",

        bounds=bounds,

        constraints=constraints

    )


    if result.success:

        return result.x


    print(
        "Max Sharpe optimization failed:",
        result.message
    )

    return weights0


def optimize_min_variance(
    cov_matrix
):

    n_assets = len(
        cov_matrix
    )


    weights0 = np.repeat(
        1 / n_assets,
        n_assets
    )


    bounds = tuple(
        (0, max_weight)
        for _ in range(n_assets)
    )


    constraints = (

        {
            "type": "eq",

            "fun":
            lambda w:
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


    print(
        "Minimum Variance optimization failed:",
        result.message
    )

    return weights0


# =====================================================
# 9. CREATE MACHINE LEARNING MODELS
# =====================================================

def create_ml_models():

    """
    Fresh models are created at every
    rebalancing date.

    This avoids carrying information
    from future training periods.
    """


    ridge_model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            Ridge(
                alpha=RIDGE_ALPHA
            )
        )

    ])


    xgb_model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",

            XGBRegressor(

                objective="reg:squarederror",

                n_estimators=
                XGB_N_ESTIMATORS,

                max_depth=
                XGB_MAX_DEPTH,

                learning_rate=
                XGB_LEARNING_RATE,

                subsample=0.8,

                colsample_bytree=0.8,

                reg_lambda=1.0,

                random_state=42,

                n_jobs=-1
            )
        )

    ])


    neural_network = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",

            MLPRegressor(

                hidden_layer_sizes=
                NN_HIDDEN_LAYERS,

                activation="relu",

                solver="adam",

                alpha=
                NN_ALPHA,

                learning_rate_init=
                NN_LEARNING_RATE,

                max_iter=
                NN_MAX_ITER,

                early_stopping=True,

                validation_fraction=0.15,

                n_iter_no_change=20,

                random_state=42
            )
        )

    ])


    return {

        "Ridge ML":
        ridge_model,

        "XGBoost ML":
        xgb_model,

        "Neural Network ML":
        neural_network

    }


# =====================================================
# 10. HOLDING PERIOD SIMULATION
# =====================================================

def simulate_holding_period(
    period_returns,
    initial_weights
):

    """
    Buy-and-hold between rebalancing dates.

    Portfolio weights drift naturally
    with asset returns.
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

            (
                1
                +
                daily_returns.values
            )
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

        index=
        period_returns.index

    )


    return (
        portfolio_returns,
        final_weights
    )


# =====================================================
# 11. TURNOVER FUNCTION
# =====================================================

def calculate_turnover(
    old_weights,
    new_weights
):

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
# 12. STRATEGIES
# =====================================================

strategy_names = [

    "Historical Max Sharpe",

    "Min Variance",

    "Equal Weight",

    "Ridge ML",

    "XGBoost ML",

    "Neural Network ML"

]


# =====================================================
# 13. STORAGE
# =====================================================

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


# Store ML forecasts for later inspection

prediction_history = {

    "Ridge ML": [],

    "XGBoost ML": [],

    "Neural Network ML": []

}


# =====================================================
# 14. PERIOD RISK-FREE RATE
# =====================================================

risk_free_period = (

    (
        1
        +
        risk_free
    )
    **
    (
        target_horizon
        /
        trading_days
    )

    - 1

)


# =====================================================
# 15. ROLLING OUT-OF-SAMPLE BACKTEST
# =====================================================

for start in range(

    window,

    len(returns),

    rebalance_frequency

):


    # =================================================
    # A. HISTORICAL RETURNS AVAILABLE TODAY
    # =================================================

    train_window = (

        returns.iloc[

            start - window:
            start

        ]

    )


    # Last date available before
    # entering the new holding period

    decision_date = (
        returns.index[
            start - 1
        ]
    )


    # =================================================
    # B. COVARIANCE MATRIX
    # =================================================

    # Convert daily covariance into
    # approximately 21-day covariance

    cov_mat = (

        train_window.cov()

        *

        target_horizon

    )


    # =================================================
    # C. HISTORICAL EXPECTED RETURNS
    # =================================================

    historical_expected_return = (

        train_window.mean()

        *

        target_horizon

    )


    # =================================================
    # D. FIND TRAINING DATES FOR ML
    # =================================================

    decision_position = (
        prices.index.get_loc(
            decision_date
        )
    )


    # We cannot train using a feature date
    # whose 21-day target ends AFTER today.

    latest_training_position = (

        decision_position

        -

        target_horizon

    )


    if latest_training_position <= 0:

        continue


    earliest_training_position = max(

        0,

        latest_training_position

        -

        ml_training_window

        +

        1

    )


    earliest_training_date = (

        prices.index[
            earliest_training_position
        ]

    )


    latest_training_date = (

        prices.index[
            latest_training_position
        ]

    )


    # =================================================
    # E. ML TRAINING DATA
    # =================================================

    ml_train = panel[

        (
            panel["Date"]
            >=
            earliest_training_date
        )

        &

        (
            panel["Date"]
            <=
            latest_training_date
        )

    ].copy()


    ml_train = (

        ml_train

        .dropna(

            subset=

            feature_columns
            +
            ["Target"]

        )

    )


    # =================================================
    # F. CURRENT FEATURES TO PREDICT
    # =================================================

    ml_predict = panel[

        panel["Date"]
        ==
        decision_date

    ].copy()


    ml_predict = (

        ml_predict

        .dropna(

            subset=
            feature_columns

        )

    )


    # Make sure ticker order is identical
    # to portfolio return order

    ml_predict = (

        ml_predict

        .set_index("Ticker")

        .reindex(
            returns.columns
        )

    )


    if ml_predict[
        feature_columns
    ].isna().any().any():

        print(
            "Missing prediction features:",
            decision_date
        )

        continue


    # =================================================
    # G. DEFINE X AND Y
    # =================================================

    X_train = (
        ml_train[
            feature_columns
        ]
    )


    y_train = (
        ml_train[
            "Target"
        ]
    )


    X_predict = (
        ml_predict[
            feature_columns
        ]
    )


    # =================================================
    # H. TRAIN ALL ML MODELS
    # =================================================

    ml_models = (
        create_ml_models()
    )


    ml_expected_returns = {}


    for (
        model_name,
        model
    ) in ml_models.items():


        model.fit(
            X_train,
            y_train
        )


        predictions = (
            model.predict(
                X_predict
            )
        )


        predictions = pd.Series(

            predictions,

            index=
            returns.columns

        )


        ml_expected_returns[
            model_name
        ] = predictions


        prediction_history[
            model_name
        ].append(

            pd.Series(

                predictions,

                index=
                returns.columns,

                name=
                decision_date

            )

        )


    # =================================================
    # I. CREATE TARGET PORTFOLIOS
    # =================================================

    historical_weights = (

        optimize_max_sharpe(

            historical_expected_return.values,

            cov_mat.values,

            risk_free_period

        )

    )


    min_variance_weights = (

        optimize_min_variance(

            cov_mat.values

        )

    )


    equal_weights = np.repeat(

        1 / len(tickers),

        len(tickers)

    )


    ridge_weights = (

        optimize_max_sharpe(

            ml_expected_returns[
                "Ridge ML"
            ].values,

            cov_mat.values,

            risk_free_period

        )

    )


    xgb_weights = (

        optimize_max_sharpe(

            ml_expected_returns[
                "XGBoost ML"
            ].values,

            cov_mat.values,

            risk_free_period

        )

    )


    nn_weights = (

        optimize_max_sharpe(

            ml_expected_returns[
                "Neural Network ML"
            ].values,

            cov_mat.values,

            risk_free_period

        )

    )


    targets = {

        "Historical Max Sharpe":
        historical_weights,

        "Min Variance":
        min_variance_weights,

        "Equal Weight":
        equal_weights,

        "Ridge ML":
        ridge_weights,

        "XGBoost ML":
        xgb_weights,

        "Neural Network ML":
        nn_weights

    }


    # =================================================
    # J. FUTURE OUT-OF-SAMPLE RETURNS
    # =================================================

    future_returns = (

        returns.iloc[

            start:

            min(

                start
                +
                rebalance_frequency,

                len(returns)

            )

        ]

    )


    if len(
        future_returns
    ) == 0:

        continue


    # =================================================
    # K. RUN EACH PORTFOLIO
    # =================================================

    for strategy in strategy_names:


        target_weights = (

            targets[
                strategy
            ]

        )


        # ---------------------------------------------
        # TURNOVER
        # ---------------------------------------------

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


        # ---------------------------------------------
        # SAVE TARGET WEIGHTS
        # ---------------------------------------------

        weights_history[
            strategy
        ].append(

            pd.Series(

                target_weights,

                index=
                returns.columns,

                name=
                decision_date

            )

        )


        # ---------------------------------------------
        # TRANSACTION COST
        # ---------------------------------------------

        cost = (

            transaction_cost

            *

            turnover

        )


        # ---------------------------------------------
        # HOLD PORTFOLIO
        # ---------------------------------------------

        (
            strategy_returns,
            final_weights

        ) = simulate_holding_period(

            future_returns,

            target_weights

        )


        # ---------------------------------------------
        # APPLY COST
        # ---------------------------------------------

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

                (
                    1
                    -
                    cost
                )

                *

                (
                    1
                    +
                    first_return
                )

                - 1

            )


        # ---------------------------------------------
        # SAVE RETURNS
        # ---------------------------------------------

        return_history[
            strategy
        ].append(

            strategy_returns

        )


        current_weights[
            strategy
        ] = (

            final_weights

        )


# =====================================================
# 16. CREATE PORTFOLIO RETURN SERIES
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


portfolio_returns_ml = pd.DataFrame(
    strategy_returns
)


# =====================================================
# 17. PERFORMANCE FUNCTION
# =====================================================

def performance_stats(
    series
):

    n_days = len(
        series
    )


    cumulative = (

        1
        +
        series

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


    annual_mean_return = (

        series.mean()

        *

        trading_days

    )


    annual_volatility = (

        series.std()

        *

        np.sqrt(
            trading_days
        )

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
# 18. FINAL PERFORMANCE COMPARISON
# =====================================================

performance_ml_project = pd.DataFrame({

    strategy:

    performance_stats(

        portfolio_returns_ml[
            strategy
        ]

    )

    for strategy
    in strategy_names

})


print(
    "\n=============================================="
)

print(
    "ROLLING OUT-OF-SAMPLE PERFORMANCE"
)

print(
    "=============================================="
)


print(
    performance_ml_project
)


# =====================================================
# 19. TURNOVER COMPARISON
# =====================================================

turnover_summary_ml = pd.DataFrame({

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
    "\n=============================================="
)

print(
    "TURNOVER COMPARISON"
)

print(
    "=============================================="
)


print(
    turnover_summary_ml
)


# =====================================================
# 20. CUMULATIVE PERFORMANCE
# =====================================================

cumulative_returns_ml = (

    1
    +
    portfolio_returns_ml

).cumprod()


plt.figure(
    figsize=(15, 8)
)


for strategy in strategy_names:

    plt.plot(

        cumulative_returns_ml.index,

        cumulative_returns_ml[
            strategy
        ],

        label=strategy,

        linewidth=2

    )


plt.title(
    "ML vs Traditional Portfolio Strategies"
)

plt.xlabel(
    "Date"
)

plt.ylabel(
    "Growth of $1"
)

plt.grid(True)

plt.legend()

plt.show()


# =====================================================
# 21. DRAWDOWN COMPARISON
# =====================================================

drawdowns_ml = (

    cumulative_returns_ml

    /

    cumulative_returns_ml.cummax()

    - 1

)


plt.figure(
    figsize=(15, 8)
)


for strategy in strategy_names:

    plt.plot(

        drawdowns_ml.index,

        drawdowns_ml[
            strategy
        ],

        label=strategy

    )


plt.title(
    "ML vs Traditional Portfolio Drawdowns"
)

plt.xlabel(
    "Date"
)

plt.ylabel(
    "Drawdown"
)

plt.grid(True)

plt.legend()

plt.show()


# =====================================================
# 22. WEIGHT HISTORY DATAFRAMES
# =====================================================

weights_dataframes = {}


for strategy in strategy_names:

    weights_dataframes[
        strategy
    ] = pd.DataFrame(

        weights_history[
            strategy
        ]

    )


# =====================================================
# 23. XGBOOST WEIGHT EVOLUTION
# =====================================================

weights_dataframes[
    "XGBoost ML"
].plot(
    figsize=(14, 7)
)


plt.title(
    "Rolling XGBoost Portfolio Weights"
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
# 24. NEURAL NETWORK WEIGHT EVOLUTION
# =====================================================

weights_dataframes[
    "Neural Network ML"
].plot(
    figsize=(14, 7)
)


plt.title(
    "Rolling Neural Network Portfolio Weights"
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
# 25. LATEST ML PREDICTIONS
# =====================================================

prediction_dataframes = {}


for model_name in prediction_history:

    prediction_dataframes[
        model_name
    ] = pd.DataFrame(

        prediction_history[
            model_name
        ]

    )


for model_name in prediction_dataframes:

    print(
        "\nLATEST EXPECTED 21-DAY RETURNS:",
        model_name
    )

    print(

        prediction_dataframes[
            model_name
        ]
        .tail(1)
        .T

    )


# =====================================================
# 26. LATEST PORTFOLIO WEIGHTS
# =====================================================

for strategy in strategy_names:

    print(
        "\nLATEST WEIGHTS:",
        strategy
    )

    print(

        weights_dataframes[
            strategy
        ]
        .tail(1)
        .T

    )


# =====================================================
# 27. SAVE RESULTS TO EXCEL
# =====================================================

with pd.ExcelWriter(
    "ml_portfolio_results.xlsx",
    engine="openpyxl"
) as writer:


    performance_ml_project.to_excel(

        writer,

        sheet_name=
        "Performance"

    )


    turnover_summary_ml.to_excel(

        writer,

        sheet_name=
        "Turnover"

    )


    portfolio_returns_ml.to_excel(

        writer,

        sheet_name=
        "Daily Returns"

    )


    cumulative_returns_ml.to_excel(

        writer,

        sheet_name=
        "Cumulative Returns"

    )


    for strategy in strategy_names:

        sheet_name = (

            strategy
            .replace(
                " ",
                "_"
            )
            [:31]

        )


        weights_dataframes[
            strategy
        ].to_excel(

            writer,

            sheet_name=
            sheet_name

        )


print(
    "\nExcel created: ml_portfolio_results.xlsx"
)


# =====================================================
# 28. BEST STRATEGY
# =====================================================

best_sharpe_strategy = (

    performance_ml_project
    .loc[
        "Sharpe Ratio"
    ]
    .idxmax()

)


best_cagr_strategy = (

    performance_ml_project
    .loc[
        "CAGR"
    ]
    .idxmax()

)


lowest_vol_strategy = (

    performance_ml_project
    .loc[
        "Annual Volatility"
    ]
    .idxmin()

)


best_drawdown_strategy = (

    performance_ml_project
    .loc[
        "Max Drawdown"
    ]
    .idxmax()

)


print(
    "\n=============================================="
)

print(
    "BEST STRATEGIES"
)

print(
    "=============================================="
)


print(
    "Highest Sharpe:",
    best_sharpe_strategy
)

print(
    "Highest CAGR:",
    best_cagr_strategy
)

print(
    "Lowest Volatility:",
    lowest_vol_strategy
)

print(
    "Best Max Drawdown:",
    best_drawdown_strategy
)


# =====================================================
# 29. FINAL SUMMARY
# =====================================================

print(
    "\n=============================================="
)

print(
    "ML PORTFOLIO PROJECT COMPLETE"
)

print(
    "=============================================="
)


print(
    "\nStrategies compared:"
)

for strategy in strategy_names:

    print(
        "-",
        strategy
    )


print(
    "\nML target horizon:",
    target_horizon,
    "trading days"
)


print(
    "Historical window:",
    window,
    "trading days"
)


print(
    "ML training window:",
    ml_training_window,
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


print(
    "Neural network architecture:",
    NN_HIDDEN_LAYERS
)