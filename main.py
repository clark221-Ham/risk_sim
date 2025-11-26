# spy_mc_evaluator_full_fixed.py
"""
Monte Carlo SPY evaluator — cleaned and robust.

This version fixes compatibility with sklearn variants that do not accept
the 'squared' kwarg by computing RMSE as np.sqrt(MSE).
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Tuple, Optional, Dict, Any


# ----------------------------
# Data helpers
# ----------------------------
def download_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Download historical OHLCV using yfinance (start inclusive, end exclusive)."""
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    return df


def download_real_future_data(ticker: str, future_start: str, future_end: str) -> pd.DataFrame:
    """Download forward (out-of-sample) prices from future_start to future_end."""
    df = yf.download(ticker, start=future_start, end=future_end, progress=False)
    return df

def count_business_days(start: str, end: str) -> int:
    """Return number of business days between two dates (start inclusive, end exclusive)."""
    d = pd.date_range(start=start, end=end, freq='B')
    return max(len(d), 1)


# ----------------------------
# Monte Carlo
# ----------------------------
def monte_carlo_simulation(df: pd.DataFrame,
                           days_forward: int = 252,
                           num_simulations: int = 200,
                           use_log_returns: bool = True,
                           random_seed: Optional[int] = None) -> np.ndarray:
    """
    Simulate forward price paths from the last price in df.
    Returns array shape (days_forward, num_simulations).
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    close = df['Close'].dropna()
    if len(close) < 2:
        raise ValueError("Need at least 2 close prices to estimate returns.")
    if use_log_returns:
        rets = np.log(close).diff().dropna()
    else:
        rets = close.pct_change().dropna()

    mu = rets.mean()
    sigma = rets.std(ddof=1)

    last_price = float(close.iloc[-1])
    sims = np.zeros((days_forward, num_simulations))

    for sim in range(num_simulations):
        if use_log_returns:
            shocks = np.random.normal(mu, sigma, days_forward)
            logpath = np.log(last_price) + np.cumsum(shocks)
            path = np.exp(logpath)
        else:
            shocks = np.random.normal(mu, sigma, days_forward)
            path = last_price * np.cumprod(1 + shocks)
        sims[:, sim] = path

    return sims


# ----------------------------
# Leakage detection
# ----------------------------
def detect_leakage(train_index: pd.DatetimeIndex, test_index: pd.DatetimeIndex) -> Dict[str, Any]:
    """
    Basic leakage checks.
    - overlap: any same dates in train and test (bad)
    - contiguous_ok: first test date is strictly after last train date (good)
    """
    overlap = bool(set(train_index).intersection(set(test_index)))
    first_test = test_index[0] if len(test_index) else None
    last_train = train_index[-1] if len(train_index) else None
    contiguous_ok = (first_test is not None and last_train is not None and first_test > last_train)
    return {
        "overlap": overlap,
        "first_test": first_test,
        "last_train": last_train,
        "contiguous_ok": contiguous_ok
    }


# ----------------------------
# Evaluation (accepts full simulations matrix)
# ----------------------------
def evaluate_forecast(simulations: np.ndarray,
                      future_dates: pd.DatetimeIndex,
                      real_df: pd.DataFrame,
                      Blow: int = 5,
                      Bhigh: int = 95,
                      shift_prediction_by: int = 1) -> Dict[str, Any]:
    """
    Evaluate forecast where `simulations` is a 2D array (days_forward x num_simulations).
    - Computes median and percentile bands inside the function.
    - shift_prediction_by enforces that predictions are compared to later actuals
      (i.e., "prediction made before outcome"). Typical value = 1 (one period).
    Returns a dictionary of metrics.
    """
    # Validate simulations shape
    if simulations.ndim == 1:
        # single path -> make 2D for consistency
        simulations = simulations.reshape(-1, 1)
    if simulations.ndim != 2:
        raise ValueError("simulations must be 2D (days_forward, num_simulations)")

    days_forward = simulations.shape[0]
    if len(future_dates) != days_forward:
        raise ValueError(f"future_dates length ({len(future_dates)}) must match simulations rows ({days_forward})")

    # Compute median and bands
    median_projection = np.median(simulations, axis=1)           # 1D: (days_forward,)
    low_band = np.percentile(simulations, Blow, axis=1)
    high_band = np.percentile(simulations, Bhigh, axis=1)

    # Create series
    median_s = pd.Series(median_projection, index=future_dates, name="median")
    band_df = pd.DataFrame({"low": low_band, "high": high_band}, index=future_dates)

    # Align actual forward prices strictly (no fill)
    actual_s = real_df['Close'].reindex(future_dates).copy()

    combined = pd.concat([median_s, actual_s], axis=1)
    combined.columns = ["median", "actual"]
    combined = combined.dropna()
    n_aligned = len(combined)

    if n_aligned == 0:
        return {"error": "No overlap between forecast dates and real_df index.", "n_aligned": 0}

    # Shift median to ensure prediction was "made earlier"
    # shifting moves predictions forward in time: prediction at t is used to forecast t+shift_prediction_by
    median_shifted = median_s.shift(shift_prediction_by).reindex(combined.index)

    # Compute log returns for better numeric stability
    median_shifted_log = np.log(median_shifted).dropna()
    actual_log = np.log(combined["actual"]).dropna()
    rets_df = pd.concat([median_shifted_log.diff(), actual_log.diff()], axis=1).dropna()
    rets_df.columns = ["median_ret", "actual_ret"]

    corr_returns = rets_df["median_ret"].corr(rets_df["actual_ret"]) if len(rets_df) > 0 else np.nan

    # Price-space errors: compute MSE then RMSE portably
    try:
        mse_price = mean_squared_error(combined["actual"], combined["median"])
        price_rmse = float(np.sqrt(mse_price))
    except Exception:
        # fallback numeric calculation
        dif = combined["actual"].values - combined["median"].values
        price_rmse = float(np.sqrt(np.nanmean(dif**2)))

    price_mae = float(mean_absolute_error(combined["actual"], combined["median"]))

    # Returns-space errors (using rets_df)
    if len(rets_df) > 0:
        try:
            mse_ret = mean_squared_error(rets_df["actual_ret"], rets_df["median_ret"])
            returns_rmse = float(np.sqrt(mse_ret))
        except Exception:
            difr = rets_df["actual_ret"].values - rets_df["median_ret"].values
            returns_rmse = float(np.sqrt(np.nanmean(difr**2)))
        returns_mae = float(mean_absolute_error(rets_df["actual_ret"], rets_df["median_ret"]))
    else:
        returns_rmse = np.nan
        returns_mae = np.nan

    # Directional hit-rate: sign of median_shifted percent-change vs actual percent-change
    dir_df = pd.concat([median_shifted.pct_change(), combined["actual"].pct_change()], axis=1).dropna()
    dir_df.columns = ["median_shifted_pct", "actual_pct"]
    if len(dir_df) > 0:
        dir_correct = np.sign(dir_df["median_shifted_pct"]) == np.sign(dir_df["actual_pct"])
        hit_rate = float(dir_correct.mean())
    else:
        hit_rate = np.nan

    # Simple strategy Sharpe: signal = sign(median_shifted returns), applied to actual percent returns
    if len(dir_df) > 1:
        signal = np.sign(dir_df["median_shifted_pct"]).shift(0).fillna(0)
        strat_rets = signal * dir_df["actual_pct"]
        if strat_rets.std(ddof=1) != 0:
            sharpe = float((strat_rets.mean() / strat_rets.std(ddof=1)) * np.sqrt(252))
        else:
            sharpe = np.nan
    else:
        sharpe = np.nan

    # Days outside band: align band_df with combined.index and check misses
    band_aligned = band_df.reindex(combined.index)
    actual_aligned = combined["actual"].reindex(band_aligned.index)
    valid_mask = (~band_aligned["low"].isna()) & (~actual_aligned.isna())
    days_outside = int(((actual_aligned[valid_mask] < band_aligned["low"][valid_mask]) |
                        (actual_aligned[valid_mask] > band_aligned["high"][valid_mask])).sum()) if valid_mask.sum() > 0 else np.nan

    metrics = {
        "n_aligned": int(n_aligned),
        "corr_returns": float(corr_returns) if not pd.isna(corr_returns) else np.nan,
        "price_rmse": float(price_rmse),
        "price_mae": float(price_mae),
        "returns_rmse": float(returns_rmse) if not pd.isna(returns_rmse) else np.nan,
        "returns_mae": float(returns_mae) if not pd.isna(returns_mae) else np.nan,
        "hit_rate": float(hit_rate) if not pd.isna(hit_rate) else np.nan,
        "strategy_sharpe": float(sharpe) if not pd.isna(sharpe) else np.nan,
        "days_outside_band": days_outside
    }

    return metrics


# ----------------------------
# Walk-forward runner
# ----------------------------
def run_walk_forward(history_df: pd.DataFrame,
                      ticker: str,
                      train_days: int = 504,
                      test_days: int = 252,
                      step_days: int = 252,
                      days_forward: int = 252,
                      num_simulations: int = 200,
                      random_seed: Optional[int] = None) -> pd.DataFrame:
    """
    Perform a walk-forward evaluation over `history_df`.
    Returns a DataFrame with metrics per fold.
    """
    dates = history_df.index.sort_values()
    folds = []
    start_pos = 0

    while True:
        train_start_i = start_pos
        train_end_i = train_start_i + train_days - 1
        test_start_i = train_end_i + 1
        test_end_i = test_start_i + test_days - 1

        if test_end_i >= len(dates):
            break

        train_idx = dates[train_start_i:train_end_i + 1]
        test_idx = dates[test_start_i:test_end_i + 1]

        train_df = history_df.loc[train_idx]
        test_df = history_df.loc[test_idx]

        # Run MC on train window
        sims = monte_carlo_simulation(train_df, days_forward=days_forward, num_simulations=num_simulations,
                                      use_log_returns=True, random_seed=random_seed)

        # Create forecast horizon dates
        last_train_date = train_df.index[-1]
        future_dates = pd.date_range(start=last_train_date, periods=days_forward + 1, freq='B')[1:]

        # Prepare real slice overlapping forecast horizon (strict alignment)
        real_future_slice = test_df.reindex(future_dates, method=None)

        metrics = evaluate_forecast(sims, future_dates, real_future_slice, Blow=5, Bhigh=95, shift_prediction_by=1)
        leakage = detect_leakage(train_df.index, real_future_slice.index)
        metrics.update({
            "train_start": train_idx[0],
            "train_end": train_idx[-1],
            "test_start": test_idx[0],
            "test_end": test_idx[-1],
            "leakage_overlap": leakage["overlap"],
            "leakage_contiguous_ok": leakage["contiguous_ok"]
        })
        folds.append(metrics)

        start_pos += step_days

    return pd.DataFrame(folds)


if __name__ == "__main__":
    # ==========================================================
    # USER PARAMETERS (FULLY FLEXIBLE)
    # ==========================================================
    ticker = "spy"

    # Train window
    train_start = "2010-01-01"
    train_end   = "2015-01-01"     # inclusive for yfinance

    # Test/evaluation window (FULL CONTROL)
    future_start = "2015-01-01"     # this was previously forced to train_end
    future_end   = "2025-01-01"     # any date you want

    num_simulations = 500
    Blow = 5
    Bhigh = 95
    random_seed = 42

    # ==========================================================
    # DOWNLOAD DATA
    # ==========================================================
    print("Downloading training data...")
    train_df = download_stock_data(ticker, start_date=train_start, end_date=train_end)

    print("Downloading evaluation data...")
    real_df = download_real_future_data(ticker, future_start=future_start, future_end=future_end)

    # Leakage check
    print("Leakage check:", detect_leakage(train_df.index, real_df.index))

    # ==========================================================
    # DETERMINE DAYS FORWARD (BASED ON ACTUAL TEST WINDOW)
    # ==========================================================
    days_forward = count_business_days(future_start, future_end)

    print(f"Test window has {days_forward} business days.")

    if days_forward < 2:
        raise ValueError("Future window too short to evaluate.")

    # ==========================================================
    # RUN MONTE CARLO
    # ==========================================================
    sims = monte_carlo_simulation(
        train_df,
        days_forward=days_forward,
        num_simulations=num_simulations,
        use_log_returns=True,
        random_seed=random_seed
    )

    # Future dates (strict business-day alignment)
    future_dates = pd.date_range(start=future_start, end=future_end, freq='B')

    # ==========================================================
    # EVALUATE
    # ==========================================================
    metrics = evaluate_forecast(
        sims,
        future_dates,
        real_df,
        Blow=Blow,
        Bhigh=Bhigh,
        shift_prediction_by=1
    )

    print("\nSingle-run evaluation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # ==========================================================
    # PLOT
    # ==========================================================
    plt.figure(figsize=(12, 6))
    plt.plot(train_df.index, train_df['Close'], color="black", label="Historical (train)")

    # Plot sample simulation paths
    n_plot_paths = min(200, sims.shape[1])
    for i in range(n_plot_paths):
        plt.plot(future_dates, sims[:, i], alpha=0.02)

    median_proj = np.median(sims, axis=1)
    plt.plot(future_dates, median_proj, color="red", linewidth=1, label="Median projection")

    low_band = np.percentile(sims, Blow, axis=1)
    high_band = np.percentile(sims, Bhigh, axis=1)
    plt.fill_between(future_dates, low_band, high_band, alpha=0.25, label=f"{Blow}-{Bhigh}% band")

    if not real_df.empty:
        plt.plot(real_df.index, real_df['Close'], color="green", linewidth=1, label="Actual forward")

    plt.legend()
    plt.title(f"{ticker} MC Forecast ({num_simulations} sims) — {future_start} → {future_end}")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.grid(True)
    plt.show()


