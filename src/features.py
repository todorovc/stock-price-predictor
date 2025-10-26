"""
Feature engineering module for stock data.
Creates technical indicators and prepares features for ML model.
"""
import pandas as pd
import numpy as np
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice


class FeatureEngineer:
    """Creates features from stock price data."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize feature engineer.
        
        Args:
            df: DataFrame with OHLCV data (Open, High, Low, Close, Volume)
        """
        self.df = df.copy()
        
    def add_moving_averages(self):
        """Add simple and exponential moving averages."""
        close = self.df['Close']
        
        # Simple Moving Averages
        self.df['SMA_10'] = SMAIndicator(close, window=10).sma_indicator()
        self.df['SMA_20'] = SMAIndicator(close, window=20).sma_indicator()
        self.df['SMA_50'] = SMAIndicator(close, window=50).sma_indicator()
        self.df['SMA_200'] = SMAIndicator(close, window=200).sma_indicator()
        
        # Exponential Moving Averages
        self.df['EMA_12'] = EMAIndicator(close, window=12).ema_indicator()
        self.df['EMA_26'] = EMAIndicator(close, window=26).ema_indicator()
        
        return self
    
    def add_momentum_indicators(self):
        """Add momentum-based technical indicators."""
        high = self.df['High']
        low = self.df['Low']
        close = self.df['Close']
        
        # RSI (Relative Strength Index)
        self.df['RSI'] = RSIIndicator(close, window=14).rsi()
        
        # MACD (Moving Average Convergence Divergence)
        macd = MACD(close)
        self.df['MACD'] = macd.macd()
        self.df['MACD_signal'] = macd.macd_signal()
        self.df['MACD_diff'] = macd.macd_diff()
        
        # Stochastic Oscillator
        stoch = StochasticOscillator(high, low, close)
        self.df['Stoch_K'] = stoch.stoch()
        self.df['Stoch_D'] = stoch.stoch_signal()
        
        return self
    
    def add_volatility_indicators(self):
        """Add volatility indicators."""
        high = self.df['High']
        low = self.df['Low']
        close = self.df['Close']
        
        # Bollinger Bands
        bb = BollingerBands(close)
        self.df['BB_high'] = bb.bollinger_hband()
        self.df['BB_low'] = bb.bollinger_lband()
        self.df['BB_mid'] = bb.bollinger_mavg()
        self.df['BB_width'] = bb.bollinger_wband()
        
        # Average True Range
        self.df['ATR'] = AverageTrueRange(high, low, close).average_true_range()
        
        return self
    
    def add_volume_indicators(self):
        """Add volume-based indicators."""
        high = self.df['High']
        low = self.df['Low']
        close = self.df['Close']
        volume = self.df['Volume']
        
        # On-Balance Volume
        self.df['OBV'] = OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        
        # Volume Weighted Average Price
        self.df['VWAP'] = VolumeWeightedAveragePrice(high, low, close, volume).volume_weighted_average_price()
        
        # Volume moving average
        self.df['Volume_MA_20'] = self.df['Volume'].rolling(window=20).mean()
        
        return self
    
    def add_price_features(self):
        """Add price-based features."""
        # Daily returns
        self.df['Returns'] = self.df['Close'].pct_change()
        
        # Log returns
        self.df['Log_Returns'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
        
        # Price momentum (rate of change)
        self.df['Momentum_5'] = self.df['Close'].pct_change(periods=5)
        self.df['Momentum_10'] = self.df['Close'].pct_change(periods=10)
        self.df['Momentum_20'] = self.df['Close'].pct_change(periods=20)
        
        # High-Low spread
        self.df['HL_Spread'] = (self.df['High'] - self.df['Low']) / self.df['Close']
        
        # Close position within daily range
        self.df['Close_Position'] = (self.df['Close'] - self.df['Low']) / (self.df['High'] - self.df['Low'])
        
        return self
    
    def add_target_variable(self, periods_ahead: int = 126):
        """
        Add target variable for prediction.
        
        Args:
            periods_ahead: Number of trading days ahead to predict (126 ≈ 6 months)
        """
        # Future price
        self.df['Future_Close'] = self.df['Close'].shift(-periods_ahead)
        
        # Future return
        self.df['Future_Return'] = (self.df['Future_Close'] - self.df['Close']) / self.df['Close']
        
        # Binary target: 1 if price goes up, 0 if down
        self.df['Target_Direction'] = (self.df['Future_Return'] > 0).astype(int)
        
        # Multi-class target: significant up (>10%), up (0-10%), down (0-10%), significant down (<-10%)
        self.df['Target_Magnitude'] = pd.cut(
            self.df['Future_Return'],
            bins=[-np.inf, -0.10, 0, 0.10, np.inf],
            labels=[0, 1, 2, 3]
        )
        
        return self
    
    def add_fundamental_features(self, fundamentals: dict):
        """
        Add fundamental indicators as features.
        
        Args:
            fundamentals: Dictionary of fundamental metrics
        """
        for key, value in fundamentals.items():
            if value is not None:
                self.df[f'Fund_{key}'] = value
        
        return self
    
    def build_all_features(self, fundamentals: dict = None, periods_ahead: int = 126):
        """
        Build all features at once.
        
        Args:
            fundamentals: Optional dictionary of fundamental metrics
            periods_ahead: Number of days ahead to predict
        """
        self.add_moving_averages()
        self.add_momentum_indicators()
        self.add_volatility_indicators()
        self.add_volume_indicators()
        self.add_price_features()
        self.add_target_variable(periods_ahead)
        
        if fundamentals:
            self.add_fundamental_features(fundamentals)
        
        return self
    
    def get_feature_df(self, drop_na: bool = True) -> pd.DataFrame:
        """
        Get the dataframe with all features.
        
        Args:
            drop_na: Whether to drop rows with NaN values
        
        Returns:
            DataFrame with engineered features
        """
        if drop_na:
            return self.df.dropna()
        return self.df
    
    def get_feature_columns(self) -> list:
        """Get list of feature column names (excluding targets and OHLCV)."""
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 
                       'Future_Close', 'Future_Return', 'Target_Direction', 'Target_Magnitude',
                       'Dividends', 'Stock Splits']
        return [col for col in self.df.columns if col not in exclude_cols]
