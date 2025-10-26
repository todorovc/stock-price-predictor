"""
Module for fetching stock data using yfinance API.
"""
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


class StockDataFetcher:
    """Fetches stock price and fundamental data."""
    
    def __init__(self, ticker: str):
        """
        Initialize the data fetcher.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
        """
        self.ticker = ticker.upper()
        self.stock = yf.Ticker(self.ticker)
    
    def fetch_historical_data(
        self, 
        period: str = "5y", 
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch historical price data.
        
        Args:
            period: Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
        
        Returns:
            DataFrame with historical price data (Open, High, Low, Close, Volume)
        """
        try:
            df = self.stock.history(period=period, interval=interval)
            if df.empty:
                raise ValueError(f"No data found for ticker {self.ticker}")
            return df
        except Exception as e:
            raise RuntimeError(f"Error fetching data for {self.ticker}: {str(e)}")
    
    def fetch_info(self) -> dict:
        """
        Fetch fundamental information about the stock.
        
        Returns:
            Dictionary with fundamental data (P/E ratio, market cap, etc.)
        """
        try:
            info = self.stock.info
            return {
                'market_cap': info.get('marketCap', None),
                'pe_ratio': info.get('trailingPE', None),
                'forward_pe': info.get('forwardPE', None),
                'peg_ratio': info.get('pegRatio', None),
                'price_to_book': info.get('priceToBook', None),
                'dividend_yield': info.get('dividendYield', None),
                'profit_margin': info.get('profitMargins', None),
                'operating_margin': info.get('operatingMargins', None),
                'roe': info.get('returnOnEquity', None),
                'debt_to_equity': info.get('debtToEquity', None),
                'current_ratio': info.get('currentRatio', None),
                'revenue_growth': info.get('revenueGrowth', None),
                'earnings_growth': info.get('earningsGrowth', None),
                'beta': info.get('beta', None),
                'fifty_two_week_high': info.get('fiftyTwoWeekHigh', None),
                'fifty_two_week_low': info.get('fiftyTwoWeekLow', None),
            }
        except Exception as e:
            print(f"Warning: Could not fetch fundamentals for {self.ticker}: {str(e)}")
            return {}
    
    def get_data_with_fundamentals(self, period: str = "5y") -> tuple[pd.DataFrame, dict]:
        """
        Fetch both historical data and fundamentals.
        
        Args:
            period: Data period for historical prices
        
        Returns:
            Tuple of (historical_data_df, fundamentals_dict)
        """
        hist_data = self.fetch_historical_data(period=period)
        fundamentals = self.fetch_info()
        return hist_data, fundamentals


def fetch_multiple_stocks(tickers: list[str], period: str = "5y") -> dict:
    """
    Fetch data for multiple stocks.
    
    Args:
        tickers: List of ticker symbols
        period: Data period
    
    Returns:
        Dictionary mapping tickers to their (historical_data, fundamentals) tuples
    """
    results = {}
    for ticker in tickers:
        try:
            fetcher = StockDataFetcher(ticker)
            results[ticker] = fetcher.get_data_with_fundamentals(period=period)
            print(f"✓ Fetched data for {ticker}")
        except Exception as e:
            print(f"✗ Failed to fetch {ticker}: {str(e)}")
            results[ticker] = None
    return results
