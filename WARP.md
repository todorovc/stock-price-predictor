# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

A quantitative ML project that predicts 6-month stock price movements using technical indicators, fundamental data, and machine learning models (Random Forest, Gradient Boosting, Logistic Regression).

## Commands

### Running the Application

```bash
# Single stock prediction (default: 6 months ahead with random forest)
python main.py --ticker AAPL

# Custom prediction period (in trading days: 126 ≈ 6 months)
python main.py --ticker AAPL --periods 126

# Use different model
python main.py --ticker GOOGL --model gradient_boosting
python main.py --ticker MSFT --model logistic

# Compare multiple stocks
python main.py --tickers AAPL MSFT GOOGL --compare

# Save trained model
python main.py --ticker AAPL --save
```

### Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_data_fetcher.py
pytest tests/test_features.py

# Run with verbose output
pytest -v

# Run specific test method
pytest tests/test_features.py::TestFeatureEngineer::test_add_moving_averages
```

### Development

```bash
# Install dependencies
pip install -r requirements.txt

# Check for issues (no formal linter configured)
python -m py_compile main.py src/*.py
```

## Architecture

### Data Flow Pipeline

The prediction system follows a 4-stage pipeline executed in `main.py`:

1. **Data Fetching** (`src/data_fetcher.py`): Uses yfinance API to retrieve historical OHLCV data and fundamental metrics (P/E, market cap, margins, etc.)

2. **Feature Engineering** (`src/features.py`): Transforms raw price data into 40+ technical indicators:
   - Moving averages (SMA, EMA)
   - Momentum indicators (RSI, MACD, Stochastic)
   - Volatility indicators (Bollinger Bands, ATR)
   - Volume indicators (OBV, VWAP)
   - Price features (returns, momentum at different periods)
   - Target variable: binary direction (up/down) N periods ahead

3. **Model Training** (`src/model.py`): Trains sklearn classifiers with time series split validation (past→train, recent→test). Includes feature scaling and cross-validation.

4. **Prediction & Evaluation**: Generates predictions with confidence scores and feature importance rankings

### Key Design Patterns

- **Time Series Awareness**: The codebase maintains temporal ordering throughout. Train/test splits always place older data in training set and recent data in test set. Target variables are created with `.shift(-periods_ahead)` to predict future price movements.

- **Modular Architecture**: Each module is independent and can be used standalone. `FeatureEngineer` returns a DataFrame that can be consumed by any ML framework. `StockPredictor` accepts any DataFrame with features and a target column.

- **Feature/Target Separation**: The system distinguishes between features (indicators) and targets (Future_Close, Future_Return, Target_Direction). Methods like `prepare_data()` and `get_feature_columns()` explicitly exclude target columns and OHLCV data.

### Important Implementation Details

- **Target Variable**: `Target_Direction` is the primary prediction target (1=price goes up, 0=price goes down) over `periods_ahead` trading days (default 126 ≈ 6 months)

- **NaN Handling**: Feature engineering creates NaN values at the beginning (e.g., SMA_200 needs 200 days) and at the end (future targets). Always use `drop_na=True` when getting feature DataFrame for training.

- **Model Persistence**: Models can be saved with `.save_model()` including the scaler and feature names. The scaler is critical - features must be transformed consistently between training and prediction.

- **Test Data Size**: Default test size is `min(252, len(data) // 4)` representing ~1 year of trading days or 25% of data, whichever is smaller.

## Project Structure

```
├── src/
│   ├── data_fetcher.py      # yfinance API wrapper, fetches OHLCV + fundamentals
│   ├── features.py          # Creates 40+ technical indicators from price data
│   └── model.py             # sklearn-based prediction models with time series CV
├── tests/                   # pytest unit tests (fixtures for sample data)
├── data/                    # Cached CSV/JSON data and saved models (gitignored)
├── main.py                  # CLI entry point, orchestrates the full pipeline
└── requirements.txt         # Python dependencies
```

## Dependencies

Core libraries:
- `yfinance`: Stock data API
- `pandas`/`numpy`: Data manipulation
- `scikit-learn`: ML models and preprocessing
- `ta`: Technical analysis library for indicators
- `pytest`: Testing framework

Data files in `data/` are gitignored (CSV, JSON, pickled models).
