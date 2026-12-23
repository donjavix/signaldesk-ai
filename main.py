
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

    if 55 < last["rsi"] < 70:
        bullish += 1
    elif 30 < last["rsi"] < 45:
        bearish += 1

    if last["adx"] < 15:
        return "ESPERAR", "Tendencia demasiado débil"

    if bullish >= 3 and bullish > bearish:
        return "CALL", "Confluencia de indicadores alcistas"

    if bearish >= 3 and bearish > bullish:
        return "PUT", "Confluencia de indicadores bajistas"

    return "ESPERAR", "No hay suficiente confirmación"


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

    signal, reason = generate_signal(df)
    last = df.iloc[-1]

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

def generate_signal(df):
    if len(df) < 60:
        return "ESPERAR", "Datos insuficientes"

    last = df.iloc[-1]
    prev = df.iloc[-2]

    values = [
        last["open"], last["close"],
        last["rsi"], last["ema20"], last["ema50"],
        last["macd_hist"], last["atr"], last["adx"],
        prev["ema20"], prev["macd_hist"]
    ]

    if not all(np.isfinite(v) for v in values):
        return "ESPERAR", "Indicadores incompletos"

    # Filtro de fuerza de tendencia
    if last["adx"] < 20:
        return "ESPERAR", "Tendencia sin fuerza suficiente"

    # Evitar movimientos demasiado extendidos
    if last["atr"] <= 0:
        return "ESPERAR", "Volatilidad no válida"

    distance = abs(last["close"] - last["ema20"])

    if distance > last["atr"] * 1.2:
        return "ESPERAR", "Precio demasiado alejado de EMA20"

    # Confirmación alcista
    bullish = (
        last["ema20"] > last["ema50"]
        and last["ema20"] > prev["ema20"]
        and last["close"] > last["ema20"]
        and last["close"] > last["open"]
        and last["close"] > prev["close"]
        and last["macd_hist"] > 0
        and last["macd_hist"] > prev["macd_hist"]
        and 52 <= last["rsi"] <= 68
    )

    # Confirmación bajista
    bearish = (
        last["ema20"] < last["ema50"]
        and last["ema20"] < prev["ema20"]
        and last["close"] < last["ema20"]
        and last["close"] < last["open"]
        and last["close"] < prev["close"]
        and last["macd_hist"] < 0
        and last["macd_hist"] < prev["macd_hist"]
        and 32 <= last["rsi"] <= 48
    )

    if bullish:
        return "CALL", "Confirmación alcista reforzada"

    if bearish:
        return "PUT", "Confirmación bajista reforzada"

    return "ESPERAR", "Falta confirmación de dirección"

def generate_signal(df):
    if len(df) < 60:
        return "ESPERAR", "Datos insuficientes"

    last = df.iloc[-1]
    prev = df.iloc[-2]

    values = [
        last["open"], last["close"], last["rsi"],
        last["ema20"], last["ema50"], last["macd_hist"],
        last["atr"], last["adx"], prev["ema20"],
        prev["macd_hist"]
    ]

    if not all(np.isfinite(v) for v in values):
        return "ESPERAR", "Indicadores incompletos"

    if last["atr"] <= 0:
        return "ESPERAR", "Volatilidad no válida"

    if last["adx"] < 12:
        return "ESPERAR", "Mercado sin tendencia suficiente"

    up = 0
    down = 0

    # Tendencia EMA
    if last["ema20"] > last["ema50"]:
        up += 1
    elif last["ema20"] < last["ema50"]:
        down += 1

    # Dirección de EMA20
    if last["ema20"] > prev["ema20"]:
        up += 1
    elif last["ema20"] < prev["ema20"]:
        down += 1

    # MACD
    if last["macd_hist"] > 0:
        up += 1
    elif last["macd_hist"] < 0:
        down += 1

    # RSI flexible
    if last["rsi"] > 50:
        up += 1
    elif last["rsi"] < 50:
        down += 1

    # Dirección de la vela
    if last["close"] > last["open"]:
        up += 1
    elif last["close"] < last["open"]:
        down += 1

    if up >= 3 and up > down:
        return "CALL", "Confluencia alcista flexible"

    if down >= 3 and down > up:
        return "PUT", "Confluencia bajista flexible"

    return "ESPERAR", "Señales todavía contradictorias"

def generate_signal(df):
    """
    Analisis experimental optimizado para temporalidades de 1 y 5 minutos.
    Utiliza la ultima vela cerrada para evitar señales sobre velas en formacion.
    """

    if len(df) < 60:
        return "ESPERAR", "Datos insuficientes para analizar"

    close = df["close"]

    # EMA rapida para movimientos cortos
    ema9 = close.ewm(span=9, adjust=False).mean()

    # Usamos la ultima vela cerrada
    last = df.iloc[-2]
    prev = df.iloc[-3]
    prev2 = df.iloc[-4]

    ema9_now = ema9.iloc[-2]
    ema9_prev = ema9.iloc[-3]

    values = [
        last["open"], last["close"], last["rsi"],
        last["ema20"], last["ema50"], last["macd_hist"],
        last["atr"], last["adx"],
        prev["close"], prev["macd_hist"],
        ema9_now, ema9_prev, prev2["close"]
    ]

    if not all(np.isfinite(v) for v in values):
        return "ESPERAR", "Indicadores incompletos"

    if last["atr"] <= 0:
        return "ESPERAR", "Volatilidad no valida"

    if last["adx"] < 10:
        return "ESPERAR", "Mercado lateral o sin fuerza"

    # Evitar entrar cuando el precio ya se ha alejado demasiado
    distance = abs(last["close"] - ema9_now)

    if distance > last["atr"] * 1.8:
        return "ESPERAR", "Movimiento demasiado extendido"

    up = 0
    down = 0

    # 1. Tendencia principal
    if last["ema20"] > last["ema50"]:
        up += 1
    elif last["ema20"] < last["ema50"]:
        down += 1

    # 2. Direccion de EMA9
    if ema9_now > ema9_prev:
        up += 1
    elif ema9_now < ema9_prev:
        down += 1

    # 3. Posicion del precio respecto a EMA9
    if last["close"] > ema9_now:
        up += 1
    elif last["close"] < ema9_now:
        down += 1

    # 4. MACD
    if last["macd_hist"] > 0:
        up += 1
    elif last["macd_hist"] < 0:
        down += 1

    # 5. RSI
    if 51 <= last["rsi"] <= 70:
        up += 1
    elif 30 <= last["rsi"] <= 49:
        down += 1

    # 6. Confirmacion de movimiento de las velas
    if last["close"] > last["open"] and last["close"] > prev["close"]:
        up += 1
    elif last["close"] < last["open"] and last["close"] < prev["close"]:
        down += 1

    # 7. Aceleracion del MACD
    if last["macd_hist"] > prev["macd_hist"]:
        up += 1
    elif last["macd_hist"] < prev["macd_hist"]:
        down += 1

    # Se exige mayoria y ventaja clara
    if up >= 4 and up - down >= 2:
        return "CALL", "Confluencia tecnica alcista"

    if down >= 4 and down - up >= 2:
        return "PUT", "Confluencia tecnica bajista"

    return "ESPERAR", "No hay confirmacion suficiente"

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

    supports = pivot_lows[pivot_lows < price]
    resistances = pivot_highs[pivot_highs > price]

    support = (
        float(supports.max()) if not supports.empty
        else float(history["low"].min())
    )

    resistance = (
        float(resistances.min()) if not resistances.empty
        else float(history["high"].max())
    )

    if support >= price:
        support = None

    if resistance <= price:
        resistance = None

    near_support = (
        support is not None
        and price - support <= atr * 0.5
    )

    near_resistance = (
        resistance is not None
        and resistance - price <= atr * 0.5
    )

    # Rupturas: el cierre atraviesa el nivel
    breakout_up = (
        resistance is not None
        and price > resistance
        and float(prev["close"]) <= resistance
    )

    breakout_down = (
        support is not None
        and price < support
        and float(prev["close"]) >= support
    )

    # Rechazos en soporte y resistencia
    bounce_up = (
        near_support
        and last["close"] > last["open"]
        and last["close"] > prev["close"]
    )

    bounce_down = (
        near_resistance
        and last["close"] < last["open"]
        and last["close"] < prev["close"]
    )

    # ---------------------------------
    # PUNTUACION DEL IMPULSO
    # ---------------------------------

    up = 0
    down = 0

    if e9 > e9_prev:
        up += 1
    elif e9 < e9_prev:
        down += 1

    if price > e9:
        up += 1
    elif price < e9:
        down += 1

    if last["close"] > prev["close"] > prev2["close"]:
        up += 2
    elif last["close"] < prev["close"] < prev2["close"]:
        down += 2

    if last["close"] > last["open"]:
        up += 1
    elif last["close"] < last["open"]:
        down += 1

    if last["macd_hist"] > prev["macd_hist"]:
        up += 1
    elif last["macd_hist"] < prev["macd_hist"]:
        down += 1

    if last["rsi"] > 52:
        up += 1
    elif last["rsi"] < 48:
        down += 1

    # La tendencia general aporta contexto
    if last["ema20"] > last["ema50"]:
        up += 1
    elif last["ema20"] < last["ema50"]:
        down += 1

    # Los soportes y resistencias aportan confirmacion
    if bounce_up:
        up += 2

    if bounce_down:
        down += 2

    if breakout_up:
        up += 2

    if breakout_down:
        down += 2

    # Evitar perseguir movimientos demasiado extendidos
    if abs(price - e9) > atr * 2:
        return "ESPERAR", "Precio demasiado alejado de EMA9"

    # No comprar directamente contra una resistencia cercana
    if near_resistance and not breakout_up:
        if down >= 5 and down - up >= 2:
            return "PUT", "Rechazo bajista en zona de resistencia"
        return "ESPERAR", "Resistencia cercana: esperar rechazo o ruptura"

    # No vender directamente contra un soporte cercano
    if near_support and not breakout_down:
        if up >= 5 and up - down >= 2:
            return "CALL", "Rebote alcista en zona de soporte"
        return "ESPERAR", "Soporte cercano: esperar rebote o ruptura"

    # Señales finales
    if up >= 5 and up - down >= 3:
        if breakout_up:
            return "CALL", "Ruptura alcista de resistencia"
        if bounce_up:
            return "CALL", "Rebote alcista confirmado en soporte"
        return "CALL", "Impulso alcista con varias confirmaciones"

    if down >= 5 and down - up >= 3:
        if breakout_down:
            return "PUT", "Ruptura bajista de soporte"
        if bounce_down:
            return "PUT", "Rechazo bajista en resistencia"
        return "PUT", "Impulso bajista con varias confirmaciones"

    return "ESPERAR", "Sin confirmacion suficiente"
