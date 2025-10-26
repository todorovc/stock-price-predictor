"""
Machine learning model for stock price prediction.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class StockPredictor:
    """Machine learning model for predicting stock price movements."""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the predictor.
        
        Args:
            model_type: Type of model ('random_forest', 'gradient_boosting', 'logistic')
        """
        self.model_type = model_type
        self.model = self._create_model()
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_trained = False
        
    def _create_model(self):
        """Create the ML model based on type."""
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == 'logistic':
            return LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        target_col: str = 'Target_Direction'
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for training.
        
        Args:
            df: DataFrame with features and target
            target_col: Name of the target column
        
        Returns:
            Tuple of (features_df, target_series)
        """
        # Remove rows with NaN in target
        df_clean = df.dropna(subset=[target_col])
        
        # Separate features and target
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume',
                       'Future_Close', 'Future_Return', 'Target_Direction', 
                       'Target_Magnitude', 'Dividends', 'Stock Splits']
        
        feature_cols = [col for col in df_clean.columns if col not in exclude_cols]
        
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        
        # Remove any remaining NaN values
        mask = ~X.isna().any(axis=1)
        X = X[mask]
        y = y[mask]
        
        self.feature_names = feature_cols
        
        return X, y
    
    def train(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        validate: bool = True
    ) -> dict:
        """
        Train the model.
        
        Args:
            X: Features dataframe
            y: Target series
            validate: Whether to perform time series cross-validation
        
        Returns:
            Dictionary with training metrics
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        # Training metrics
        train_pred = self.model.predict(X_scaled)
        train_accuracy = accuracy_score(y, train_pred)
        
        results = {
            'train_accuracy': train_accuracy,
            'n_samples': len(X),
            'n_features': X.shape[1]
        }
        
        # Time series cross-validation
        if validate and len(X) > 500:
            tscv = TimeSeriesSplit(n_splits=5)
            cv_scores = cross_val_score(
                self.model, 
                X_scaled, 
                y, 
                cv=tscv, 
                scoring='accuracy'
            )
            results['cv_mean_accuracy'] = cv_scores.mean()
            results['cv_std_accuracy'] = cv_scores.std()
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features dataframe
        
        Returns:
            Array of predictions
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Features dataframe
        
        Returns:
            Array of prediction probabilities
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Evaluate model performance.
        
        Args:
            X: Features dataframe
            y: True labels
        
        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        
        return {
            'accuracy': accuracy_score(y, predictions),
            'confusion_matrix': confusion_matrix(y, predictions),
            'classification_report': classification_report(y, predictions),
            'predictions': predictions,
            'probabilities': probabilities
        }
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance (for tree-based models).
        
        Args:
            top_n: Number of top features to return
        
        Returns:
            DataFrame with feature importance
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained first")
        
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("Model does not support feature importance")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'StockPredictor':
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        
        Returns:
            Loaded StockPredictor instance
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        predictor = cls(model_type=model_data['model_type'])
        predictor.model = model_data['model']
        predictor.scaler = model_data['scaler']
        predictor.feature_names = model_data['feature_names']
        predictor.is_trained = True
        
        return predictor


def train_and_evaluate_model(
    df: pd.DataFrame,
    target_col: str = 'Target_Direction',
    model_type: str = 'random_forest',
    test_size: int = 252  # ~1 year of trading days
) -> Tuple[StockPredictor, dict]:
    """
    Train and evaluate a model with time series split.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of target column
        model_type: Type of model to use
        test_size: Number of samples for test set
    
    Returns:
        Tuple of (trained_model, evaluation_results)
    """
    # Initialize predictor
    predictor = StockPredictor(model_type=model_type)
    
    # Prepare data
    X, y = predictor.prepare_data(df, target_col)
    
    # Time series split (train on past, test on recent)
    X_train = X.iloc[:-test_size]
    X_test = X.iloc[-test_size:]
    y_train = y.iloc[:-test_size]
    y_test = y.iloc[-test_size:]
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train
    train_results = predictor.train(X_train, y_train, validate=True)
    print(f"Training accuracy: {train_results['train_accuracy']:.4f}")
    
    if 'cv_mean_accuracy' in train_results:
        print(f"CV accuracy: {train_results['cv_mean_accuracy']:.4f} (+/- {train_results['cv_std_accuracy']:.4f})")
    
    # Evaluate on test set
    test_results = predictor.evaluate(X_test, y_test)
    print(f"Test accuracy: {test_results['accuracy']:.4f}")
    print("\nClassification Report:")
    print(test_results['classification_report'])
    
    return predictor, {**train_results, **test_results}
