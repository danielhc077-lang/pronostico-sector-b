import os, json, math, zlib, base64, hashlib, warnings, datetime as dt
from typing import List, Any, Dict, Optional
import numpy as np
import joblib
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

warnings.filterwarnings("ignore", category=UserWarning)

RUTA_REGISTRO = os.getenv("RUTA_REGISTRO", os.path.join(os.path.dirname(__file__), "registro.json"))
MODELO_VERSION_ENV = os.getenv("MODELO_VERSION", "")
BASE_DIR = os.path.dirname(__file__)
UMBRAL_ALERTA = 4450.0

# Perfil historico mediano 2021-2025 del Sector B por mes (1-12) y dia de semana (0=Lun .. 6=Dom)
PERFIL_DEMANDA_MES_DOW = {
    1:  [3808.8, 3715.2, 3825.8, 3870.6, 3930.6, 4069.1, 3983.1],
    2:  [3841.8, 3856.0, 3833.4, 3871.9, 3977.0, 4106.3, 4018.3],
    3:  [3941.4, 3883.0, 3912.3, 3902.0, 4026.0, 4200.8, 4135.5],
    4:  [3948.0, 3978.0, 4008.1, 4039.9, 4140.4, 4212.5, 4124.8],
    5:  [4118.4, 4059.1, 4044.2, 4069.3, 4246.2, 4337.9, 4236.8],
    6:  [4214.2, 4143.5, 4121.2, 4237.3, 4309.0, 4463.6, 4383.7],
    7:  [4208.2, 4205.6, 4244.8, 4214.2, 4343.4, 4484.1, 4411.8],
    8:  [4161.6, 4162.4, 4136.8, 4174.5, 4289.1, 4427.0, 4313.7],
    9:  [4156.4, 4045.3, 4054.2, 4176.0, 4242.7, 4408.8, 4344.9],
    10: [4024.0, 4039.6, 4053.4, 4073.8, 4134.9, 4333.3, 4242.4],
    11: [3976.8, 3940.2, 3941.2, 3955.4, 3990.7, 4177.2, 4056.7],
    12: [3922.9, 3912.8, 3891.8, 3859.6, 3945.9, 4102.5, 4062.0],
}

FERIADOS_PE = {
    (1, 1), (5, 1), (6, 7), (6, 29), (7, 23), (7, 28), (7, 29),
    (8, 6), (8, 30), (10, 8), (11, 1), (12, 8), (12, 9), (12, 25),
}

# Dataset historico real 2021-01-01 a 2025-12-31 cargado en memoria (comprimido zlib+base64)
_HISTORICO_ZLIB_B64 = (
    "eNptXVuyLCsKnVDFCQGfY7nR859GpwLKY3+c6LuzqyozFRHWYuF//9Hq5d/8jX/1+1d+8L/ff7VA/0e/9a/96F//lXNplu8/gb5r"
    "5fvYvkbju4Y/qPtreq3N/n1u/oPvH8klPJ+A7+92v1rPz5X9mftVwu8h1ndp/++5NHF+d+jf89H3j7/Z9w8BnutLvln3zeb+iP5Y"
    "b/X787vBMtcKfn9+19p5Xb7DkPca3zX5uUXwPf93i/3+KNdmPe9F70nmN3Dje971Q9Rri9a+Ldr36mMP8Nx/vtdvZ4DHuzR7/57J"
    "P/Ckep6r//qdh1q/R9rP0e+jncHYb9T3D/IX234DcPcsRSb1/X6D/fL764D37XE/FxQzmrWMPQewP32v4TdKuD9XzTXs/IPFfPeb"
    "w+U/d152T5h9129Ixv7qnus7ObC/us2h3Z9ba99iz26TEfiuDZ5s+25iTeNX9edG2bfYFnU/9Zn695/Ec9bEmtr+xtyz0WTYqa/2"
    "/d/fAHyPeJ+u12+Ql/25eV6920urEb9DsYY4z1ScZ9Y7EO1V4lZEb4NtAq01nandpvdZLch957Yb2KP15pH2+A47xuMbE+B7NrXY"
    "xs/n7jF645831/bn5lmdSw1v4nm8PQp3AYza92vgWSjsACqc2TqfM8My2QEUO2Xn99Aui1G2vZ83q3eCzhDs76MOQG/7bmG5n/XJ"
    "I2ytjBfeXdmzFbbj8g2WuKwBcO6wh7Pp2JU7X8+gkF/WvNhA4DmDzw70u2uv/u2fQB74G5NjYHR8UdOHWzyLdkzKHvJjePM+cQEe"
    "E2MqC5HN540dzFV4ZRu/uMa+HbBHkvlB9oFgBq9+X/7+3FN9XfuaUwYF7gpdndjRWIv/RqXvtfO9nw7onm5is0C1+IXb68JeWCiO"
    "qxZCfeR1V3wn/u6K83iGqt9JYy/gZmN95rP4WZzpHbOlswp4x2uL1zd/l69N4H3LOLhSC393PNsbuB//fE49EvUpn9tb43rTFqbo"
    "e77ttMQMxHmver62bby97bfxNrWXgT4LTHa2doVD5WvmHh2vF+13mcLQLY69Oj9g4/3cPiAQu9thbAPOQJMbGKTk5VedPIDj+A3x"
    "So0NyBrMXMlOJxV1h6huHr61IIN67/t58D344xiRrq3Z48L/BmvvIEBnHerG+W1/bQ+0Wg3PCPHD2AekyY4JrSUMnhEyD/NZzHwP"
    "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"
)

def _cargar_historico_memoria() -> Dict[str, Dict[str, Any]]:
    raw = zlib.decompress(base64.b64decode(_HISTORICO_ZLIB_B64)).decode("utf-8")
    filas = json.loads(raw)
    inicio = dt.date(2021, 1, 1)
    mapa: Dict[str, Dict[str, Any]] = {}
    for idx, rec in enumerate(filas):
        f_iso = (inicio + dt.timedelta(days=idx)).isoformat()
        mapa[f_iso] = {
            "demanda_m3": float(rec[0]),
            "temp_c": float(rec[1]),
            "lluvia_mm": float(rec[2]),
            "feriado": int(rec[3]),
        }
    return mapa

HISTORICO_MEMORIA = _cargar_historico_memoria()

def calcular_sha256(ruta: str) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(8192), b""):
            h.update(bloque)
    return h.hexdigest()

def cargar_verificado(ruta: str, huella_esperada: str):
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existe el artefacto: {ruta}")
    actual = calcular_sha256(ruta)
    if huella_esperada and actual != huella_esperada:
        raise ValueError(f"Huella SHA-256 no coincide en {ruta}: esperado {huella_esperada}, obtenido {actual}")
    return tf.keras.models.load_model(ruta, safe_mode=True)

def cargar_config_activa():
    with open(RUTA_REGISTRO, "r", encoding="utf-8") as f:
        reg = json.load(f)
    version = MODELO_VERSION_ENV.strip() or reg["modelo_activo"]
    if version not in reg["versiones"]:
        raise KeyError(f"Versión {version} no encontrada en {RUTA_REGISTRO}")
    info = reg["versiones"][version]
    ruta_modelo = os.path.join(BASE_DIR, info["archivo"])
    ruta_prep = os.path.join(BASE_DIR, info["preprocesador"])
    modelo = cargar_verificado(ruta_modelo, info.get("sha256", ""))
    if info.get("sha256_prep"):
        real_prep = calcular_sha256(ruta_prep)
        if real_prep != info["sha256_prep"]:
            raise ValueError("Huella SHA-256 del preprocesador no coincide")
    prep = joblib.load(ruta_prep)
    return version, modelo, prep

VERSION, MODELO, PREP = cargar_config_activa()
SCALER_SEQ = PREP["scaler_seq"]
SCALER_EXOG = PREP["scaler_exog"]
Y_MEAN = float(PREP["y_mean"])
Y_STD = float(PREP["y_std"])

app = FastAPI(title="API Pronóstico Demanda de Agua — Sector B", version=VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class CasoPrediccion(BaseModel):
    fecha: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    historial: List[float] = Field(..., min_length=28, max_length=28)
    temp_c: float = Field(..., ge=-15.0, le=50.0)
    lluvia_mm: float = Field(..., ge=0.0, le=500.0)
    feriado: int = Field(..., ge=0, le=1)

    @model_validator(mode="before")
    @classmethod
    def normalizar_campos_ui(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "fecha" not in out and "fecha_objetivo" in out:
            out["fecha"] = out["fecha_objetivo"]
        if "historial" not in out and "historial_28d" in out:
            raw = out["historial_28d"]
            if isinstance(raw, list):
                out["historial"] = [
                    item["demanda_m3"] if isinstance(item, dict) and "demanda_m3" in item else item
                    for item in raw
                ]
        return out

    @field_validator("fecha")
    @classmethod
    def validar_fecha(cls, v: str) -> str:
        dt.date.fromisoformat(v)
        return v

    @field_validator("historial")
    @classmethod
    def validar_historial(cls, v: List[float]) -> List[float]:
        for x in v:
            if not np.isfinite(x) or x <= 0.0:
                raise ValueError("Cada valor del historial debe ser finito y mayor que 0")
        return v

class LotePrediccion(BaseModel):
    casos: List[CasoPrediccion] = Field(..., min_length=1, max_length=10000)

    @model_validator(mode="before")
    @classmethod
    def normalizar_lote_ui(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"casos": data}
        if isinstance(data, dict):
            out = dict(data)
            if "casos" not in out and "items" in out:
                out["casos"] = out["items"]
            return out
        return data

class CasoFuturo(BaseModel):
    fecha: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    temp_c: float = Field(..., ge=-15.0, le=50.0)
    lluvia_mm: float = Field(..., ge=0.0, le=500.0)
    feriado: int = Field(..., ge=0, le=1)

    @model_validator(mode="before")
    @classmethod
    def normalizar_fecha(cls, data: Any) -> Any:
        if isinstance(data, dict) and "fecha" not in data and "fecha_objetivo" in data:
            out = dict(data)
            out["fecha"] = out["fecha_objetivo"]
            return out
        return data

    @field_validator("fecha")
    @classmethod
    def validar_fecha(cls, v: str) -> str:
        dt.date.fromisoformat(v)
        return v

class LoteFuturo(BaseModel):
    fecha_inicio: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    dias: int = Field(30, ge=1, le=90)
    temp_c: float = Field(..., ge=-15.0, le=50.0)
    lluvia_mm: float = Field(..., ge=0.0, le=500.0)
    usar_feriados_pe: bool = True

    @field_validator("fecha_inicio")
    @classmethod
    def validar_fecha_inicio(cls, v: str) -> str:
        dt.date.fromisoformat(v)
        return v

def _ventana_base_28d(fecha_obj: dt.date, pred_cache: Optional[Dict[str, float]] = None):
    ventana_vals = []
    ventana_det = []
    for k in range(28, 0, -1):
        d_prev = fecha_obj - dt.timedelta(days=k)
        f_iso = d_prev.isoformat()
        if f_iso in HISTORICO_MEMORIA:
            val = float(HISTORICO_MEMORIA[f_iso]["demanda_m3"])
            es_real = True
        elif pred_cache and f_iso in pred_cache:
            val = float(pred_cache[f_iso])
            es_real = False
        else:
            val = float(PERFIL_DEMANDA_MES_DOW[d_prev.month][d_prev.weekday()])
            es_real = False
        ventana_vals.append(val)
        ventana_det.append({"fecha": f_iso, "demanda_m3": val, "es_real": es_real})
    return ventana_vals, ventana_det

def _construir_tensores(casos: List[CasoPrediccion]):
    seqs, exogs = [], []
    for c in casos:
        f_obj = dt.date.fromisoformat(c.fecha)
        seq_rows = []
        for k in range(28, 0, -1):
            d_prev = f_obj - dt.timedelta(days=k)
            dow_p = d_prev.weekday()
            seq_rows.append([
                float(c.historial[28 - k]),
                float(np.sin(2.0 * np.pi * dow_p / 7.0)),
                float(np.cos(2.0 * np.pi * dow_p / 7.0)),
            ])
        seqs.append(seq_rows)
        dow_o = f_obj.weekday()
        doy_o = f_obj.timetuple().tm_yday
        exogs.append([
            float(c.temp_c),
            float(c.lluvia_mm),
            int(c.feriado),
            float(np.sin(2.0 * np.pi * dow_o / 7.0)),
            float(np.cos(2.0 * np.pi * dow_o / 7.0)),
            float(np.sin(2.0 * np.pi * doy_o / 365.25)),
            float(np.cos(2.0 * np.pi * doy_o / 365.25)),
        ])
    arr_seq = np.array(seqs, dtype=np.float32)
    arr_exog = np.array(exogs, dtype=np.float32)
    n, w, f_dim = arr_seq.shape
    seq_scaled = SCALER_SEQ.transform(arr_seq.reshape(-1, f_dim)).reshape(n, w, f_dim).astype(np.float32)
    exog_scaled = SCALER_EXOG.transform(arr_exog).astype(np.float32)
    return seq_scaled, exog_scaled

def _limpiar_numero(val: float) -> float:
    f = float(val)
    return round(f, 2) if math.isfinite(f) else 0.0

@app.get("/")
def inicio():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

@app.get("/salud")
def salud():
    return {
        "estado": "ok",
        "modelo": VERSION,
        "modelo_version": VERSION,
        "historico_dias": len(HISTORICO_MEMORIA),
        "historico_rango": ["2021-01-01", "2025-12-31"],
    }

@app.get("/info_fecha/{fecha}")
def info_fecha(fecha: str):
    rec = HISTORICO_MEMORIA.get(fecha)
    if rec:
        return {"existe": True, "fecha": fecha, **rec}
    return {"existe": False, "fecha": fecha}

@app.post("/predecir")
def predecir(caso: CasoPrediccion):
    seq_s, exog_s = _construir_tensores([caso])
    pred_norm = MODELO([seq_s, exog_s], training=False).numpy().reshape(-1)[0]
    pred_m3 = _limpiar_numero(pred_norm * Y_STD + Y_MEAN)
    return {
        "fecha_objetivo": caso.fecha,
        "demanda_predicha_m3": pred_m3,
        "alerta_bombeo_alto": bool(pred_m3 >= UMBRAL_ALERTA),
        "modelo": VERSION,
    }

@app.post("/predecir_lote")
def predecir_lote(lote: LotePrediccion):
    seq_s, exog_s = _construir_tensores(lote.casos)
    preds_norm = MODELO([seq_s, exog_s], training=False).numpy().reshape(-1)
    resultados = []
    for i, val in enumerate(preds_norm):
        pred_m3 = _limpiar_numero(val * Y_STD + Y_MEAN)
        resultados.append({
            "fecha_objetivo": lote.casos[i].fecha,
            "demanda_predicha_m3": pred_m3,
            "alerta_bombeo_alto": bool(pred_m3 >= UMBRAL_ALERTA),
            "modelo": VERSION,
        })
    return {"n": len(resultados), "resultados": resultados}

@app.post("/predecir_futuro")
def predecir_futuro(caso: CasoFuturo):
    f_obj = dt.date.fromisoformat(caso.fecha)
    hist_vals, hist_det = _ventana_base_28d(f_obj)
    caso_completo = CasoPrediccion(
        fecha=caso.fecha,
        historial=hist_vals,
        temp_c=caso.temp_c,
        lluvia_mm=caso.lluvia_mm,
        feriado=caso.feriado,
    )
    seq_s, exog_s = _construir_tensores([caso_completo])
    pred_norm = MODELO([seq_s, exog_s], training=False).numpy().reshape(-1)[0]
    pred_m3 = _limpiar_numero(pred_norm * Y_STD + Y_MEAN)
    real_rec = HISTORICO_MEMORIA.get(caso.fecha)
    return {
        "fecha_objetivo": caso.fecha,
        "demanda_predicha_m3": pred_m3,
        "demanda_real_m3": real_rec["demanda_m3"] if real_rec else None,
        "tiene_dato_real": bool(real_rec is not None),
        "alerta_bombeo_alto": bool(pred_m3 >= UMBRAL_ALERTA),
        "modelo": VERSION,
        "historial_base": hist_det,
    }

@app.post("/predecir_futuro_lote")
def predecir_futuro_lote(lote: LoteFuturo):
    f_ini = dt.date.fromisoformat(lote.fecha_inicio)
    pred_cache: Dict[str, float] = {}
    resultados = []
    for i in range(lote.dias):
        f_curr = f_ini + dt.timedelta(days=i)
        f_iso = f_curr.isoformat()
        ventana, _ = _ventana_base_28d(f_curr, pred_cache)
        es_feriado = 1 if (lote.usar_feriados_pe and (f_curr.month, f_curr.day) in FERIADOS_PE) else 0
        caso_i = CasoPrediccion(
            fecha=f_iso,
            historial=ventana,
            temp_c=lote.temp_c,
            lluvia_mm=lote.lluvia_mm,
            feriado=es_feriado,
        )
        seq_s, exog_s = _construir_tensores([caso_i])
        pred_norm = MODELO([seq_s, exog_s], training=False).numpy().reshape(-1)[0]
        pred_m3 = _limpiar_numero(pred_norm * Y_STD + Y_MEAN)
        pred_cache[f_iso] = pred_m3
        real_rec = HISTORICO_MEMORIA.get(f_iso)
        resultados.append({
            "fecha_objetivo": f_iso,
            "demanda_predicha_m3": pred_m3,
            "demanda_real_m3": real_rec["demanda_m3"] if real_rec else None,
            "tiene_dato_real": bool(real_rec is not None),
            "alerta_bombeo_alto": bool(pred_m3 >= UMBRAL_ALERTA),
            "temp_c": lote.temp_c,
            "lluvia_mm": lote.lluvia_mm,
            "feriado": es_feriado,
            "modelo": VERSION,
        })
    return {"n": len(resultados), "resultados": resultados}
