import os
import requests
from fastapi import FastAPI, HTTPException

app = FastAPI(title="SIGNALDESK AI")

API_KEY = os.getenv("TWELVE_DATA_API_KEY")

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
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API de datos todavía no configurada"
        )

    allowed = ["1min", "5min", "15min", "30min", "1h", "4h"]
    if interval not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Intervalo no válido"
        )

    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": symbol.upper(),
                "interval": interval,
                "outputsize": 100,
                "apikey": API_KEY
            },
            timeout=20
        )

        data = response.json()

        if response.status_code != 200 or "values" not in data:
            raise HTTPException(
                status_code=502,
                detail=data.get("message", "Datos no disponibles")
            )

        return {
            "symbol": symbol.upper(),
            "interval": interval,
            "values": data["values"]
        }

    except requests.RequestException:
        raise HTTPException(
            status_code=502,
            detail="No se pudo conectar con Twelve Data"
        )
