
import os
import requests
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException

app = FastAPI(title="SIGNALDESK AI")

API_KEY = os.getenv("TWELVE_DATA_API_KEY")

ALLOWED = ["1min", "5min", "15min", "30min", "1h", "4h"]


def get_candles(symbol, interval, outputsize=200):
    if not API_KEY:
        raise HTTPException(503, "API de datos no configurada")

    if interval not in ALLOWED:
        raise HTTPException(400, "Intervalo no válido")

    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": symbol.upper(),
                "interval": interval,
                "outputsize": outputsize,
                "apikey": API_KEY
            },
            timeout=20
        )
        response.raise_for_status()
        data = response.json()

    except requests.RequestException:
        raise HTTPException(502, "Error conectando con Twelve Data")

    if "values" not in data:
        raise HTTPException(
            502, data.get("message", "Datos no disponibles")
        )

    df = pd.DataFrame(data["values"])
    df = df.iloc[::-1].reset_index(drop=True)

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < 60:
        raise HTTPException(502, "No hay suficientes velas para analizar")

    return df


def calculate_indicators(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema20"] = close.ewm(span=20, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()
    avg_loss = losses.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    previous_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    up = high.diff()
    down = -low.diff()

    plus_dm = up.where((up > down) & (up > 0), 0)
    minus_dm = down.where((down > up) & (down > 0), 0)

    atr14 = df["atr"].replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean() / atr14
    minus_di = 100 * minus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean() / atr14

    denominator = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denominator

    df["adx"] = dx.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    return df


def generate_signal(df):
    last = df.iloc[-1]

    values = [
        last["rsi"], last["ema20"], last["ema50"],
        last["macd_hist"], last["atr"], last["adx"]
    ]

    if not all(np.isfinite(v) for v in values):
        return "ESPERAR", "Indicadores incompletos"

    bullish = 0
    bearish = 0

    if last["ema20"] > last["ema50"]:
        bullish += 1
    elif last["ema20"] < last["ema50"]:
        bearish += 1

    if last["macd_hist"] > 0:
        bullish += 1
    elif last["macd_hist"] < 0:
        bearish += 1

    if last["rsi"] > 55 and last["rsi"] < 70:
        bullish += 1
    elif last["rsi"] < 45 and last["rsi"] > 30:
        bearish += 1

    if last["adx"] < 15:
        return "ESPERAR", "Tendencia demasiado débil"

    if bullish >= 3 and bullish > bearish:
        return "ALZA", "Confluencia de indicadores alcistas"

    if bearish >= 3 and bearish > bullish:
        return "BAJA", "Confluencia de indicadores bajistas"

    return "ESPERAR", "No hay suficiente confirmación"


@app.get("/")
def home():
    return {
        "app": "SIGNALDESK AI",
        "status": "Servidor preparado"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/candles")
def candles(symbol: str = "EUR/USD", interval: str = "5min"):
    df = get_candles(symbol, interval)
    return {
        "symbol": symbol.upper(),
        "interval": interval,
        "values": df.to_dict(orient="records")
    }


@app.get("/analyze")
def analyze(symbol: str = "EUR/USD", interval: str = "5min"):
    df = get_candles(symbol, interval)
    df = calculate_indicators(df)

    signal, reason = generate_signal(df)
    last = df.iloc[-1]

    return {
        "app": "SIGNALDESK AI",
        "symbol": symbol.upper(),
        "interval": interval,
        "signal": signal,
        "reason": reason,
        "indicators": {
            "rsi": round(float(last["rsi"]), 2),
            "ema20": round(float(last["ema20"]), 6),
            "ema50": round(float(last["ema50"]), 6),
            "macd_hist": round(float(last["macd_hist"]), 8),
            "atr": round(float(last["atr"]), 8),
            "adx": round(float(last["adx"]), 2)
        },
        "note": "Señal experimental; no es una probabilidad calibrada."
    }

FOREX_PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF",
    "AUD/USD", "USD/CAD", "NZD/USD", "EUR/GBP",
    "EUR/JPY", "EUR/CHF", "EUR/AUD", "EUR/CAD",
    "EUR/NZD", "GBP/JPY", "GBP/CHF", "GBP/AUD",
    "GBP/CAD", "GBP/NZD", "AUD/JPY", "AUD/CHF",
    "AUD/CAD", "AUD/NZD", "CAD/JPY", "CAD/CHF",
    "NZD/JPY", "NZD/CHF", "NZD/CAD", "CHF/JPY",
    "EUR/SEK", "EUR/NOK", "USD/SEK", "USD/NOK",
    "USD/MXN", "USD/ZAR", "USD/SGD", "USD/HKD",
    "USD/TRY", "USD/CNH"
]


@app.get("/scan")
def scan(interval: str = "5min"):
    if interval not in ALLOWED:
        raise HTTPException(400, "Intervalo no válido")

    results = []

    for symbol in FOREX_PAIRS:
        try:
            df = get_candles(symbol, interval, outputsize=100)
            df = calculate_indicators(df)

            signal, reason = generate_signal(df)
            last = df.iloc[-1]

            results.append({
                "symbol": symbol,
                "signal": signal,
                "reason": reason,
                "rsi": round(float(last["rsi"]), 2),
                "adx": round(float(last["adx"]), 2)
            })

        except Exception as error:
            results.append({
                "symbol": symbol,
                "signal": "ERROR",
                "reason": str(error)
            })

    results.sort(
        key=lambda item: (
            item["signal"] == "ERROR",
            item["signal"] == "ESPERAR"
        )
    )

    return {
        "app": "SIGNALDESK AI",
        "interval": interval,
        "total_pairs": len(results),
        "results": results,
        "note": "Escáner experimental; señales no validadas."
    }
