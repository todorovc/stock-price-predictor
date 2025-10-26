# Stock Price Predictor

A machine learning project to predict 6-month stock price movements based on fundamental indicators and technical analysis.

## Overview

This project implements a quantitative value investing approach by analyzing:
- Historical price data
- Technical indicators (moving averages, RSI, MACD)
- Fundamental indicators
- Volume patterns

## Features

- Fetch stock data using yfinance API
- Feature engineering with technical indicators
- Machine learning model for price movement prediction
- Time series validation with short feedback cycles

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --ticker AAPL --periods 6
```

## Project Structure

```
├── src/
│   ├── data_fetcher.py      # Fetch stock data
│   ├── features.py          # Feature engineering
│   └── model.py             # ML prediction model
├── tests/                   # Unit tests
├── data/                    # Cached data
├── main.py                  # Main script
└── requirements.txt         # Dependencies
```

## Inspiration

Based on the beginner ML project guide from [Elite Data Science](https://elitedatascience.com/machine-learning-projects-for-beginners).
