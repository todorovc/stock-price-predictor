"""
Unit tests for features module.
"""
import pytest
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from features import FeatureEngineer


@pytest.fixture
def sample_data():
    """Create sample OHLCV data for testing."""
    dates = pd.date_range('2020-01-01', periods=300, freq='D')
    np.random.seed(42)
    
    close_prices = 100 + np.cumsum(np.random.randn(300) * 2)
    
    df = pd.DataFrame({
        'Open': close_prices + np.random.randn(300) * 0.5,
        'High': close_prices + np.abs(np.random.randn(300) * 1),
        'Low': close_prices - np.abs(np.random.randn(300) * 1),
        'Close': close_prices,
        'Volume': np.random.randint(1000000, 10000000, 300)
    }, index=dates)
    
    return df


class TestFeatureEngineer:
    """Test cases for FeatureEngineer."""
    
    def test_init(self, sample_data):
        """Test initialization."""
        engineer = FeatureEngineer(sample_data)
        assert isinstance(engineer.df, pd.DataFrame)
        assert len(engineer.df) == len(sample_data)
    
    def test_add_moving_averages(self, sample_data):
        """Test adding moving averages."""
        engineer = FeatureEngineer(sample_data)
        engineer.add_moving_averages()
        
        assert 'SMA_10' in engineer.df.columns
        assert 'SMA_20' in engineer.df.columns
        assert 'SMA_50' in engineer.df.columns
        assert 'EMA_12' in engineer.df.columns
        assert 'EMA_26' in engineer.df.columns
    
    def test_add_momentum_indicators(self, sample_data):
        """Test adding momentum indicators."""
        engineer = FeatureEngineer(sample_data)
        engineer.add_momentum_indicators()
        
        assert 'RSI' in engineer.df.columns
        assert 'MACD' in engineer.df.columns
        assert 'MACD_signal' in engineer.df.columns
        assert 'Stoch_K' in engineer.df.columns
    
    def test_add_volatility_indicators(self, sample_data):
        """Test adding volatility indicators."""
        engineer = FeatureEngineer(sample_data)
        engineer.add_volatility_indicators()
        
        assert 'BB_high' in engineer.df.columns
        assert 'BB_low' in engineer.df.columns
        assert 'BB_mid' in engineer.df.columns
        assert 'ATR' in engineer.df.columns
    
    def test_add_volume_indicators(self, sample_data):
        """Test adding volume indicators."""
        engineer = FeatureEngineer(sample_data)
        engineer.add_volume_indicators()
        
        assert 'OBV' in engineer.df.columns
        assert 'VWAP' in engineer.df.columns
        assert 'Volume_MA_20' in engineer.df.columns
    
    def test_add_price_features(self, sample_data):
        """Test adding price features."""
        engineer = FeatureEngineer(sample_data)
        engineer.add_price_features()
        
        assert 'Returns' in engineer.df.columns
        assert 'Log_Returns' in engineer.df.columns
        assert 'Momentum_5' in engineer.df.columns
        assert 'HL_Spread' in engineer.df.columns
    
    def test_add_target_variable(self, sample_data):
        """Test adding target variable."""
        engineer = FeatureEngineer(sample_data)
        engineer.add_target_variable(periods_ahead=20)
        
        assert 'Future_Close' in engineer.df.columns
        assert 'Future_Return' in engineer.df.columns
        assert 'Target_Direction' in engineer.df.columns
        assert 'Target_Magnitude' in engineer.df.columns
    
    def test_add_fundamental_features(self, sample_data):
        """Test adding fundamental features."""
        engineer = FeatureEngineer(sample_data)
        fundamentals = {'pe_ratio': 25.5, 'market_cap': 1000000000}
        engineer.add_fundamental_features(fundamentals)
        
        assert 'Fund_pe_ratio' in engineer.df.columns
        assert 'Fund_market_cap' in engineer.df.columns
    
    def test_build_all_features(self, sample_data):
        """Test building all features at once."""
        engineer = FeatureEngineer(sample_data)
        fundamentals = {'pe_ratio': 25.5}
        engineer.build_all_features(fundamentals=fundamentals, periods_ahead=20)
        
        # Check various features exist
        assert 'SMA_10' in engineer.df.columns
        assert 'RSI' in engineer.df.columns
        assert 'BB_high' in engineer.df.columns
        assert 'OBV' in engineer.df.columns
        assert 'Returns' in engineer.df.columns
        assert 'Target_Direction' in engineer.df.columns
        assert 'Fund_pe_ratio' in engineer.df.columns
    
    def test_get_feature_df(self, sample_data):
        """Test getting feature dataframe."""
        engineer = FeatureEngineer(sample_data)
        engineer.build_all_features(periods_ahead=20)
        
        df_with_na = engineer.get_feature_df(drop_na=False)
        df_without_na = engineer.get_feature_df(drop_na=True)
        
        assert len(df_without_na) <= len(df_with_na)
        assert not df_without_na.isnull().any().any()
    
    def test_get_feature_columns(self, sample_data):
        """Test getting feature column names."""
        engineer = FeatureEngineer(sample_data)
        engineer.build_all_features(periods_ahead=20)
        
        feature_cols = engineer.get_feature_columns()
        
        assert isinstance(feature_cols, list)
        assert 'Close' not in feature_cols
        assert 'Target_Direction' not in feature_cols
        assert len(feature_cols) > 0
