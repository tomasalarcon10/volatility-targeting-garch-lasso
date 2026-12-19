"""Download 15+ years of daily data on your own computer (under a minute, about 1 MB):

    pip install yfinance pandas
    python src/fetch.py

S&P 500 index (^GSPC), the SPY ETF (adjusted, dividends included), the VIX and 3-month VIX (^VIX, ^VIX3M) and the
13-week T-bill yield (^IRX), from Yahoo Finance. Writes data/raw/daily.csv.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["^GSPC", "SPY", "^VIX", "^VIX3M", "^IRX"]
START, END = "2010-06-01", "2026-12-19"


def main():
    import yfinance as yf

    px = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"][TICKERS].dropna(subset=["^GSPC"])
    out = ROOT / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    px.round(6).to_csv(out / "daily.csv")
    print(f"saved daily.csv {px.shape}, {px.index[0].date()} to {px.index[-1].date()}; missing: {px.isna().sum().to_dict()}")


if __name__ == "__main__":
    main()
