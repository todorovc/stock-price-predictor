#!/usr/bin/env python3
"""
Main script for stock price prediction.

Usage:
    python main.py --ticker AAPL --periods 126
    python main.py --ticker GOOGL --model gradient_boosting
    python main.py --tickers AAPL MSFT GOOGL --compare
"""
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_fetcher import StockDataFetcher, fetch_multiple_stocks
from features import FeatureEngineer
from model import StockPredictor, train_and_evaluate_model
import pandas as pd


def predict_single_stock(
    ticker: str,
    periods_ahead: int = 126,
    model_type: str = 'random_forest',
    period: str = '5y',
    save_model: bool = False
):
    """
    Run prediction pipeline for a single stock.
    
    Args:
        ticker: Stock ticker symbol
        periods_ahead: Number of trading days ahead to predict (126 ≈ 6 months)
        model_type: Type of ML model to use
        period: Historical data period to fetch
        save_model: Whether to save the trained model
    """
    print(f"\n{'='*60}")
    print(f"Stock Price Prediction for {ticker}")
    print(f"{'='*60}\n")
    
    # Step 1: Fetch data
    print("Step 1: Fetching stock data...")
    fetcher = StockDataFetcher(ticker)
    hist_data, fundamentals = fetcher.get_data_with_fundamentals(period=period)
    print(f"✓ Fetched {len(hist_data)} days of historical data")
    print(f"✓ Date range: {hist_data.index[0].date()} to {hist_data.index[-1].date()}")
    
    # Step 2: Feature engineering
    print("\nStep 2: Engineering features...")
    engineer = FeatureEngineer(hist_data)
    engineer.build_all_features(fundamentals=fundamentals, periods_ahead=periods_ahead)
    feature_df = engineer.get_feature_df(drop_na=True)
    print(f"✓ Created {len(engineer.get_feature_columns())} features")
    print(f"✓ Valid samples after feature engineering: {len(feature_df)}")
    
    # Step 3: Train and evaluate model
    print(f"\nStep 3: Training {model_type} model...")
    predictor, results = train_and_evaluate_model(
        feature_df,
        target_col='Target_Direction',
        model_type=model_type,
        test_size=min(252, len(feature_df) // 4)  # Use 1 year or 25% for testing
    )
    
    # Step 4: Show feature importance
    if model_type in ['random_forest', 'gradient_boosting']:
        print("\nTop 10 Most Important Features:")
        importance = predictor.get_feature_importance(top_n=10)
        for idx, row in importance.iterrows():
            print(f"  {row['feature']:.<40} {row['importance']:.4f}")
    
    # Step 5: Make prediction for current data
    print("\n" + "="*60)
    print("Current Prediction")
    print("="*60)
    
    # Get the most recent complete data point
    recent_data = feature_df.iloc[[-1]]
    if not recent_data.empty:
        X_recent, _ = predictor.prepare_data(recent_data, target_col='Target_Direction')
        if not X_recent.empty:
            prediction = predictor.predict(X_recent)[0]
            probability = predictor.predict_proba(X_recent)[0]
            
            current_price = hist_data['Close'].iloc[-1]
            print(f"\nCurrent Price: ${current_price:.2f}")
            print(f"Prediction: {'UP ↑' if prediction == 1 else 'DOWN ↓'}")
            print(f"Confidence: {max(probability):.1%}")
            print(f"Probabilities: [Down: {probability[0]:.1%}, Up: {probability[1]:.1%}]")
    
    # Step 6: Save model if requested
    if save_model:
        model_path = f"data/{ticker}_{model_type}_model.pkl"
        Path("data").mkdir(exist_ok=True)
        predictor.save_model(model_path)
        print(f"\n✓ Model saved to {model_path}")
    
    print("\n" + "="*60 + "\n")


def compare_multiple_stocks(
    tickers: list,
    periods_ahead: int = 126,
    model_type: str = 'random_forest',
    period: str = '5y'
):
    """
    Compare predictions for multiple stocks.
    
    Args:
        tickers: List of stock ticker symbols
        periods_ahead: Number of trading days ahead to predict
        model_type: Type of ML model to use
        period: Historical data period to fetch
    """
    print(f"\n{'='*60}")
    print(f"Comparing {len(tickers)} stocks")
    print(f"{'='*60}\n")
    
    results = []
    
    for ticker in tickers:
        try:
            print(f"\nProcessing {ticker}...")
            
            # Fetch and prepare data
            fetcher = StockDataFetcher(ticker)
            hist_data, fundamentals = fetcher.get_data_with_fundamentals(period=period)
            
            engineer = FeatureEngineer(hist_data)
            engineer.build_all_features(fundamentals=fundamentals, periods_ahead=periods_ahead)
            feature_df = engineer.get_feature_df(drop_na=True)
            
            # Train model
            predictor, _ = train_and_evaluate_model(
                feature_df,
                target_col='Target_Direction',
                model_type=model_type,
                test_size=min(252, len(feature_df) // 4)
            )
            
            # Make prediction
            recent_data = feature_df.iloc[[-1]]
            X_recent, _ = predictor.prepare_data(recent_data, target_col='Target_Direction')
            
            if not X_recent.empty:
                prediction = predictor.predict(X_recent)[0]
                probability = predictor.predict_proba(X_recent)[0]
                current_price = hist_data['Close'].iloc[-1]
                
                results.append({
                    'Ticker': ticker,
                    'Current Price': f"${current_price:.2f}",
                    'Prediction': 'UP ↑' if prediction == 1 else 'DOWN ↓',
                    'Confidence': f"{max(probability):.1%}",
                    'Up Probability': f"{probability[1]:.1%}"
                })
        
        except Exception as e:
            print(f"✗ Error processing {ticker}: {str(e)}")
    
    # Display comparison table
    print("\n" + "="*60)
    print("Comparison Results")
    print("="*60 + "\n")
    
    if results:
        df_results = pd.DataFrame(results)
        print(df_results.to_string(index=False))
    else:
        print("No results to display")
    
    print("\n" + "="*60 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Predict stock price movements using machine learning'
    )
    parser.add_argument(
        '--ticker',
        type=str,
        help='Stock ticker symbol (e.g., AAPL, GOOGL)'
    )
    parser.add_argument(
        '--tickers',
        type=str,
        nargs='+',
        help='Multiple stock tickers to compare'
    )
    parser.add_argument(
        '--periods',
        type=int,
        default=126,
        help='Number of trading days ahead to predict (default: 126 ≈ 6 months)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='random_forest',
        choices=['random_forest', 'gradient_boosting', 'logistic'],
        help='Type of ML model to use (default: random_forest)'
    )
    parser.add_argument(
        '--period',
        type=str,
        default='5y',
        help='Historical data period (default: 5y)'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save the trained model'
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare multiple stocks'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.ticker and not args.tickers:
        parser.print_help()
        print("\nError: Must specify either --ticker or --tickers")
        sys.exit(1)
    
    # Run prediction
    try:
        if args.compare and args.tickers:
            compare_multiple_stocks(
                args.tickers,
                periods_ahead=args.periods,
                model_type=args.model,
                period=args.period
            )
        elif args.ticker:
            predict_single_stock(
                args.ticker,
                periods_ahead=args.periods,
                model_type=args.model,
                period=args.period,
                save_model=args.save
            )
        elif args.tickers:
            for ticker in args.tickers:
                predict_single_stock(
                    ticker,
                    periods_ahead=args.periods,
                    model_type=args.model,
                    period=args.period,
                    save_model=args.save
                )
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
