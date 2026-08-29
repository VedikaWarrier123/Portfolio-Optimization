"""
Risk Parity / Factor-Based Portfolio Optimization
===================================================
DATA (all real, no synthetic values):
  1. "S&P 500 Stock Data" (Kaggle, camnugent/sandp500)
     -> https://www.kaggle.com/datasets/camnugent/sandp500
     File used: all_stocks_5yr.csv (real daily OHLCV for S&P 500 tickers)
  2. Fama-French 3-Factor daily data (Ken French's Data Library, free,
     public, non-Kaggle) -> fetched live via pandas_datareader, which
     downloads directly from
     https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
     Factors used: Mkt-RF, SMB, HML, RF (real, daily, no synthetic values)

WHAT THIS SCRIPT BUILDS (all computed from the real data above):
  1. Risk Parity portfolio: weights such that every asset contributes
     EQUALLY to total portfolio risk (solved via constrained
     optimization on the real sample covariance matrix).
  2. Markowitz Max-Sharpe portfolio: classic mean-variance optimal
     weights on the same real return series.
  3. "60/40" benchmark: 60% real market factor (Mkt-RF + RF, i.e. the
     real market return) + 40% real risk-free rate (RF) as the
     cash/bond-like leg — both series are real Fama-French data, not
     fabricated bond returns.
  4. Performance comparison: annualized return, volatility, Sharpe
     ratio, max drawdown for all three portfolios (real numbers).
  5. Factor regression: OLS of each portfolio's real excess returns on
     the real Fama-French factors, to see factor loadings (beta to
     market, size, value).

REQUIRED INPUT FILE
--------------------
all_stocks_5yr.csv   (from the Kaggle dataset above)
Columns expected: date, open, high, low, close, volume, Name

RUN
---
python risk_parity.py --csv all_stocks_5yr.csv --tickers AAPL,MSFT,JPM,XOM,JNJ,PG,KO,DIS,CAT,GE
"""

import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
import pandas_datareader.data as web

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# 1. LOAD REAL STOCK DATA
# ---------------------------------------------------------------------------

def load_prices(csv_path: str, tickers: list) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df[df["Name"].isin(tickers)]
    missing = set(tickers) - set(df["Name"].unique())
    if missing:
        raise ValueError(f"These tickers were not found in {csv_path}: "
                          f"{missing}. Check spelling/availability in your "
                          f"copy of the Kaggle dataset.")
    prices = df.pivot(index="date", columns="Name", values="close").sort_index()
    prices = prices.dropna(how="any")  # keep only dates with full real data
    return prices


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


# ---------------------------------------------------------------------------
# 2. FETCH REAL FAMA-FRENCH FACTOR DATA (Ken French Data Library, free)
# ---------------------------------------------------------------------------

def fetch_fama_french(start, end) -> pd.DataFrame:
    """
    Downloads the real daily Fama-French 3-factor dataset live from Ken
    French's Data Library via pandas_datareader. Returns Mkt-RF, SMB,
    HML, RF in decimal form (the raw file is in percent).
    """
    ff = web.DataReader("F-F_Research_Data_Factors_daily", "famafrench",
                         start=start, end=end)[0]
    ff = ff / 100.0  # convert from percent to decimal
    ff.index = ff.index.to_timestamp() if hasattr(ff.index, "to_timestamp") else ff.index
    return ff


# ---------------------------------------------------------------------------
# 3. RISK PARITY OPTIMIZATION (equal risk contribution)
# ---------------------------------------------------------------------------

def risk_contributions(weights, cov):
    port_vol = np.sqrt(weights @ cov @ weights)
    marginal_contrib = cov @ weights
    return weights * marginal_contrib / port_vol


def risk_parity_objective(weights, cov):
    rc = risk_contributions(weights, cov)
    target = rc.mean()
    return np.sum((rc - target) ** 2)


def solve_risk_parity(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    x0 = np.repeat(1 / n, n)
    bounds = [(0.0001, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    result = minimize(risk_parity_objective, x0, args=(cov,),
                       method="SLSQP", bounds=bounds,
                       constraints=constraints,
                       options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Risk parity optimization failed: {result.message}")
    return result.x


# ---------------------------------------------------------------------------
# 4. MARKOWITZ MAX-SHARPE OPTIMIZATION
# ---------------------------------------------------------------------------

def solve_max_sharpe(mean_returns: np.ndarray, cov: np.ndarray,
                      risk_free_daily: float) -> np.ndarray:
    n = len(mean_returns)

    def neg_sharpe(w):
        port_return = w @ mean_returns
        port_vol = np.sqrt(w @ cov @ w)
        return -(port_return - risk_free_daily) / port_vol

    x0 = np.repeat(1 / n, n)
    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds,
                       constraints=constraints,
                       options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Max-Sharpe optimization failed: {result.message}")
    return result.x


# ---------------------------------------------------------------------------
# 5. PORTFOLIO PERFORMANCE METRICS
# ---------------------------------------------------------------------------

def performance_summary(daily_returns: pd.Series, risk_free_daily: pd.Series):
    ann_return = (1 + daily_returns).prod() ** (TRADING_DAYS / len(daily_returns)) - 1
    ann_vol = daily_returns.std() * np.sqrt(TRADING_DAYS)
    excess = daily_returns - risk_free_daily.reindex(daily_returns.index).fillna(0)
    sharpe = (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS)

    cum = (1 + daily_returns).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()

    return {
        "annualized_return": round(ann_return, 4),
        "annualized_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(max_dd, 4),
    }


# ---------------------------------------------------------------------------
# 6. FACTOR REGRESSION (real OLS on real factor data)
# ---------------------------------------------------------------------------

def factor_regression(port_returns: pd.Series, ff: pd.DataFrame) -> pd.Series:
    aligned = ff.reindex(port_returns.index).dropna()
    y = (port_returns.reindex(aligned.index) - aligned["RF"])
    X = sm.add_constant(aligned[["Mkt-RF", "SMB", "HML"]])
    model = sm.OLS(y, X, missing="drop").fit()
    return model.params, model.rsquared, model


# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Risk Parity / Factor-Based Portfolio Optimization "
                     "(real S&P 500 prices + real Fama-French factors)")
    parser.add_argument("--csv", default="all_stocks_5yr.csv",
                         help="Path to the Kaggle all_stocks_5yr.csv file")
    parser.add_argument("--tickers", default="AAPL,MSFT,JPM,XOM,JNJ,PG,KO,DIS,CAT,GE",
                         help="Comma-separated list of real tickers present "
                              "in the CSV to build the portfolio from")
    args = parser.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",")]

    print(f"Loading real prices for {tickers} from {args.csv} ...")
    prices = load_prices(args.csv, tickers)
    returns = compute_daily_returns(prices)
    print(f"Loaded {len(returns)} real trading days from "
          f"{returns.index.min().date()} to {returns.index.max().date()}")

    print("\nFetching real Fama-French daily factor data "
          "(Ken French Data Library, live download) ...")
    ff = fetch_fama_french(returns.index.min(), returns.index.max())
    print(f"Fetched {len(ff)} real factor observations.")

    mean_returns = returns.mean().values
    cov = returns.cov().values
    risk_free_daily = ff["RF"]
    avg_rf_daily = risk_free_daily.reindex(returns.index).fillna(method="ffill").mean()

    # --- Risk Parity portfolio ------------------------------------------------
    rp_weights = solve_risk_parity(cov)
    rp_returns = returns @ rp_weights
    rp_perf = performance_summary(rp_returns, risk_free_daily)

    # --- Markowitz Max-Sharpe portfolio ---------------------------------------
    ms_weights = solve_max_sharpe(mean_returns, cov, avg_rf_daily)
    ms_returns = returns @ ms_weights
    ms_perf = performance_summary(ms_returns, risk_free_daily)

    # --- 60/40 benchmark (60% real market factor, 40% real risk-free) --------
    market_daily = (ff["Mkt-RF"] + ff["RF"]).reindex(returns.index)
    sixty_forty_returns = 0.6 * market_daily + 0.4 * risk_free_daily.reindex(returns.index)
    sixty_forty_returns = sixty_forty_returns.dropna()
    sf_perf = performance_summary(sixty_forty_returns, risk_free_daily)

    # --- Report weights --------------------------------------------------------
    print("\n=== Risk Parity Weights (equal risk contribution) ===")
    for t, w in zip(tickers, rp_weights):
        print(f"  {t:6s}: {w:.4f}")

    print("\n=== Markowitz Max-Sharpe Weights ===")
    for t, w in zip(tickers, ms_weights):
        print(f"  {t:6s}: {w:.4f}")

    # --- Report performance -----------------------------------------------------
    print("\n=== Performance Comparison (real, annualized) ===")
    summary = pd.DataFrame({
        "Risk Parity": rp_perf,
        "Max Sharpe (Markowitz)": ms_perf,
        "60/40 (Mkt/RF benchmark)": sf_perf,
    }).T
    print(summary)

    # --- Factor regressions -------------------------------------------------
    print("\n=== Factor Loadings: Risk Parity Portfolio (real OLS) ===")
    params, r2, _ = factor_regression(rp_returns, ff)
    print(params)
    print(f"R-squared: {r2:.3f}")

    print("\n=== Factor Loadings: Max-Sharpe Portfolio (real OLS) ===")
    params2, r2_2, _ = factor_regression(ms_returns, ff)
    print(params2)
    print(f"R-squared: {r2_2:.3f}")


if __name__ == "__main__":
    main()
