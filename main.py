import os
import requests
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(title="SIGNALDESK AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://donjavix.github.io"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)
API_KEY = os.getenv("TWELVE_DATA_API_KEY")

ALLOWED = {
    "1min": "1min",
    "5min": "5min",
    "15min": "15min",
    "30min": "30min",
    "1h": "1h",
    "4h": "4h"
}


def get_candles(symbol, interval, outputsize=200):
    if not API_KEY:
        raise HTTPException(503, "API de datos no configurada")

    if interval not in ALLOWED:
        raise HTTPException(400, "Temporalidad no disponible")

    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": symbol.upper(),
                "interval": ALLOWED[interval],
                "outputsize": outputsize,
                "apikey": API_KEY
            },
            timeout=20
        )
        response.raise_for_status()
        data = response.json()

    except requests.RequestException:
        raise HTTPException(502, "Error conectando con proveedor de datos")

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
        raise HTTPException(502, "No hay suficientes velas")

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


# Acierto medido en la vela siguiente (EUR/USD, 1 sep - 13 nov 2026):
# temporalidad -> patron -> (porcentaje, numero de casos)
PATTERN_STATS = {'1min': {'Marubozu bajista': (49.5, 3528), 'Tres velas rojas': (50.2, 5938), 'Marubozu alcista': (50.1, 3219), 'Estrella fugaz': (48.9, 1594), 'Tres velas verdes': (48.8, 5543), 'Envolvente alcista': (48.9, 3613), 'Envolvente bajista': (50.5, 3900), 'Martillo': (45.8, 1603)}, '5min': {'Martillo': (52.7, 334), 'Envolvente bajista': (51.4, 974), 'Envolvente alcista': (50.4, 983), 'Marubozu alcista': (53.7, 350), 'Tres velas rojas': (52.3, 1689), 'Marubozu bajista': (51.2, 406), 'Tres velas verdes': (45.8, 1334), 'Estrella fugaz': (49.0, 367)}, '15min': {'Tres velas verdes': (44.8, 464), 'Tres velas rojas': (49.4, 549), 'Martillo': (50.4, 139), 'Marubozu bajista': (49.1, 116), 'Envolvente bajista': (51.3, 380), 'Envolvente alcista': (43.1, 332), 'Marubozu alcista': (45.7, 94), 'Estrella fugaz': (50.9, 110)}, '30min': {'Envolvente bajista': (53.5, 200), 'Tres velas rojas': (47.3, 275), 'Martillo': (43.0, 86), 'Envolvente alcista': (38.6, 176), 'Estrella fugaz': (51.6, 64), 'Tres velas verdes': (45.0, 218), 'Marubozu bajista': (47.7, 44), 'Marubozu alcista': (45.5, 33)}, '1h': {'Tres velas rojas': (46.7, 150), 'Tres velas verdes': (45.6, 114), 'Envolvente bajista': (49.5, 103), 'Envolvente alcista': (47.0, 83), 'Estrella fugaz': (79.2, 24), 'Marubozu bajista': (60.0, 15), 'Martillo': (41.2, 34), 'Marubozu alcista': (40.0, 15)}, '4h': {'Envolvente bajista': (40.0, 30), 'Tres velas rojas': (65.9, 41), 'Envolvente alcista': (62.5, 16), 'Tres velas verdes': (45.5, 33), 'Estrella fugaz': (71.4, 7), 'Martillo': (33.3, 12), 'Marubozu bajista': (40.0, 5), 'Marubozu alcista': (25.0, 4)}}


def detect_pattern(df):
    """Patron de la ultima vela cerrada: (nombre, CALL o PUT) o None."""
    o, h, l, c = (
        [float(x) for x in df[k].iloc[-6:-1]]
        for k in ("open", "high", "low", "close")
    )
    b = [round(c[i] - o[i], 6) for i in range(5)]
    body, rng = abs(b[4]), round(h[4] - l[4], 6)
    upper = h[4] - max(o[4], c[4])
    lower = min(o[4], c[4]) - l[4]

    if body > 0 and lower >= 2 * body and upper <= body and c[3] < c[0]:
        return "Martillo", "CALL"
    if body > 0 and upper >= 2 * body and lower <= body and c[3] > c[0]:
        return "Estrella fugaz", "PUT"
    if (b[4] > 0 > b[3] and c[4] > o[3] and o[4] <= c[3]
            and body > abs(b[3])):
        return "Envolvente alcista", "CALL"
    if (b[4] < 0 < b[3] and c[4] < o[3] and o[4] >= c[3]
            and body > abs(b[3])):
        return "Envolvente bajista", "PUT"
    if rng > 0 and body >= rng * 0.9:
        return ("Marubozu alcista", "CALL") if b[4] > 0 else ("Marubozu bajista", "PUT")
    if all(x > 0 for x in b[2:]):
        return "Tres velas verdes", "CALL"
    if all(x < 0 for x in b[2:]):
        return "Tres velas rojas", "PUT"
    return None


def generate_signal(df):
    """
    Analisis experimental para 1 y 5 minutos.
    Incluye EMA9, impulso reciente, soportes y resistencias.
    Utiliza la ultima vela cerrada.
    """

    if len(df) < 60:
        return "ESPERAR", "Datos insuficientes"

    required_columns = [
        "open", "high", "low", "close",
        "rsi", "macd_hist", "adx", "atr", "ema20", "ema50"
    ]

    if any(col not in df.columns for col in required_columns):
        return "ESPERAR", "Faltan datos para el analisis"

    close = df["close"]
    ema9 = close.ewm(span=9, adjust=False).mean()

    last = df.iloc[-2]
    prev = df.iloc[-3]
    prev2 = df.iloc[-4]

    e9 = ema9.iloc[-2]
    e9_prev = ema9.iloc[-3]

    values = [
        last["close"], last["open"], last["high"], last["low"],
        last["rsi"], last["macd_hist"], last["adx"], last["atr"],
        last["ema20"], last["ema50"],
        prev["close"], prev["macd_hist"],
        prev2["close"], e9, e9_prev
    ]

    if any(pd.isna(v) for v in values):
        return "ESPERAR", "Indicadores incompletos"

    atr = float(last["atr"])
    price = float(last["close"])

    if atr <= 0 or last["adx"] < 8:
        return "ESPERAR", "Mercado sin fuerza suficiente"

    # ---------------------------------
    # SOPORTES Y RESISTENCIAS
    # Buscamos maximos y minimos locales
    # de las velas anteriores.
    # ---------------------------------

    history = df.iloc[-42:-2].copy()

    pivot_lows = history[
        history["low"] ==
        history["low"].rolling(5, center=True).min()
    ]["low"].dropna()

    pivot_highs = history[
        history["high"] ==
        history["high"].rolling(5, center=True).max()
    ]["high"].dropna()

    # Los niveles se buscan respecto al cierre anterior,
    # para poder detectar cuando la vela actual los rompe.
    prev_close = float(prev["close"])
    supports = pivot_lows[pivot_lows <= prev_close]
    resistances = pivot_highs[pivot_highs >= prev_close]

    support = float(supports.max()) if not supports.empty else None
    resistance = float(resistances.min()) if not resistances.empty else None

    near_support = (
        support is not None
        and 0 <= price - support <= atr * 0.5
    )

    near_resistance = (
        resistance is not None
        and 0 <= resistance - price <= atr * 0.5
    )

    # ---------------------------------
    # REGLAS DE ENTRADA
    # Todas las condiciones son obligatorias.
    # ---------------------------------

    if last["adx"] < 20:
        return "ESPERAR", "Tendencia sin fuerza (ADX menor de 20)"

    if abs(price - e9) > atr * 1.2:
        return "ESPERAR", "Precio demasiado alejado de EMA9"

    trend_up = last["ema20"] > last["ema50"] and price > last["ema20"]
    trend_down = last["ema20"] < last["ema50"] and price < last["ema20"]

    if not (trend_up or trend_down):
        return "ESPERAR", "Sin tendencia clara entre precio y medias"

    if trend_up:
        if near_resistance:
            return "ESPERAR", "Resistencia demasiado cerca"

        if (
            e9 > e9_prev
            and last["close"] > last["open"]
            and last["macd_hist"] > prev["macd_hist"]
            and 50 <= last["rsi"] <= 68
        ):
            return "CALL", "A favor de la tendencia alcista"

    if trend_down:
        if near_support:
            return "ESPERAR", "Soporte demasiado cerca"

        if (
            e9 < e9_prev
            and last["close"] < last["open"]
            and last["macd_hist"] < prev["macd_hist"]
            and 32 <= last["rsi"] <= 50
        ):
            return "PUT", "A favor de la tendencia bajista"

    return "ESPERAR", "Falta confirmación de la vela"


@app.get("/")
def home():
    return {
        "app": "SIGNALDESK AI",
        "status": "Servidor preparado",
        "market": "NORMAL",
        "platform": "Pocket Option",
        "mode": "Analisis experimental"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/markets")
def markets():
    return {
        "normal": True,
        "otc": False,
        "message": "OTC desactivado hasta disponer de datos propios verificados"
    }


@app.get("/timeframes")
def timeframes():
    return {
        "available": list(ALLOWED.keys()),
        "disabled": ["5s", "10s", "15s", "30s"]
    }


@app.get("/candles")
def candles(
    symbol: str = "EUR/USD",
    interval: str = "5min",
    market: str = "NORMAL"
):
    if market.upper() != "NORMAL":
        raise HTTPException(400, "Solo está disponible el mercado NORMAL")

    df = get_candles(symbol, interval)

    return {
        "symbol": symbol.upper(),
        "market": "NORMAL",
        "interval": interval,
        "values": df.to_dict(orient="records")
    }


@app.get("/analyze")
def analyze(
    symbol: str = "EUR/USD",
    interval: str = "5min",
    market: str = "NORMAL"
):
    if market.upper() != "NORMAL":
        raise HTTPException(400, "Solo está disponible el mercado NORMAL")

    df = get_candles(symbol, interval)
    df = calculate_indicators(df)

    rule_signal, rule_reason = generate_signal(df)
    pattern = detect_pattern(df)

    if pattern is None:
        signal, reason = "ESPERAR", "Sin patrón en la última vela cerrada"
    else:
        name, signal = pattern
        reason = "Patrón: " + name + ". "
        rate, cases = PATTERN_STATS.get(interval, {}).get(name, (None, 0))
        if cases < 100:
            reason += "Pocos casos para medir su acierto."
        else:
            reason += f"Acierto histórico {rate} % en {cases} casos"
            reason += " (mínimo necesario 52,1 %)."
        if rule_signal == signal:
            reason += " Coincide con las reglas de tendencia."
        else:
            reason += " Las reglas de tendencia no lo confirman."

    last = df.iloc[-2]  # misma vela cerrada que usa la señal

    return {
        "app": "SIGNALDESK AI",
        "platform": "Pocket Option",
        "market": "NORMAL",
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
        "note": "Analisis experimental. No garantiza resultados ni representa una probabilidad de acierto."
    }

@app.get("/otc-test")
def otc_test():
    otc_key = os.getenv("OTCHARTS_API_KEY")

    if not otc_key:
        raise HTTPException(
            503,
            "OTCHARTS_API_KEY no está configurada"
        )

    try:
        response = requests.get(
            "https://otcharts.com/v1/candles",
            params={
                "venue": "otc",
                "symbol": "EURUSD_otc",
                "tf": 60,
                "limit": 5
            },
            headers={
                "Authorization": f"Bearer {otc_key}"
            },
            timeout=20
        )

        response.raise_for_status()
        data = response.json()

    except requests.RequestException as e:
        detail = str(e)

        if e.response is not None:
            detail += " | Respuesta OTCharts: " + e.response.text[:500]

        raise HTTPException(502, detail)

    except ValueError:
        raise HTTPException(
            502,
            "Respuesta no válida de OTCharts"
        )

    candles = data.get("candles")

    if not isinstance(candles, list) or not candles:
        raise HTTPException(
            502,
            "No se recibieron velas OTC"
        )

    return {
        "status": "ok",
        "source": "OTCharts",
        "market": "OTC",
        "symbol": "EURUSD_otc",
        "timeframe_seconds": 60,
        "count": len(candles),
        "candles": candles,
        "note": "Datos históricos OTC pendientes de verificación."
    }
