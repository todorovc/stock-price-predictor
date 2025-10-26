"""
Unit tests for data_fetcher module.
"""
import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_fetcher import StockDataFetcher
import pandas as pd


class TestStockDataFetcher:
    """Test cases for StockDataFetcher."""
    
    def test_init(self):
        """Test initialization."""
        fetcher = StockDataFetcher('AAPL')
        assert fetcher.ticker == 'AAPL'
        assert fetcher.stock is not None
    
    def test_ticker_uppercase(self):
        """Test that ticker is converted to uppercase."""
        fetcher = StockDataFetcher('aapl')
        assert fetcher.ticker == 'AAPL'
    
    def test_fetch_historical_data(self):
        """Test fetching historical data."""
        fetcher = StockDataFetcher('AAPL')
        df = fetcher.fetch_historical_data(period='1mo')
        
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert 'Close' in df.columns
        assert 'Open' in df.columns
        assert 'High' in df.columns
        assert 'Low' in df.columns
        assert 'Volume' in df.columns
    
    def test_fetch_info(self):
        """Test fetching fundamental info."""
        fetcher = StockDataFetcher('AAPL')
        info = fetcher.fetch_info()
        
        assert isinstance(info, dict)
        assert 'market_cap' in info
        assert 'pe_ratio' in info
    
    def test_get_data_with_fundamentals(self):
        """Test getting both historical data and fundamentals."""
        fetcher = StockDataFetcher('AAPL')
        hist_data, fundamentals = fetcher.get_data_with_fundamentals(period='1mo')
        
        assert isinstance(hist_data, pd.DataFrame)
        assert isinstance(fundamentals, dict)
        assert not hist_data.empty
    
    def test_invalid_ticker(self):
        """Test handling of invalid ticker."""
        fetcher = StockDataFetcher('INVALIDTICKER123')
        
        with pytest.raises(RuntimeError):
            fetcher.fetch_historical_data()
