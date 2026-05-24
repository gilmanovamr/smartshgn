"""
Бэкенд Telegram mini-app «СмартШГН».

Считает на сервере (numpy/scipy/pandas нельзя унести в браузер),
отдаёт фронтенду JSON с точками динамограммы и диагнозом, плюс
PNG для скачивания.

Запуск:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""

import os
import hmac
import hashlib
from urllib.parse import parse_qsl

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles

from smartshgn.core import (PumpJackParams, read_current_bytes, analyze,
                             list_records_bytes)
from smartshgn.core.dynacard import build_dynacard
from smartshgn.core.classifier import classify_dynacard
from smartshgn.core.render import render_png

app = FastAPI(title="СмартШГН API", version="2.0")

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
MAX_FILE_MB = 8


# --------------------------------------------------------------------------
# Проверка подписи Telegram WebApp (initData). Защищает API от чужих запросов.
# --------------------------------------------------------------------------
def verify_telegram_init_data(init_data: str) -> bool:
    if not BOT_TOKEN:                       # в dev-режиме проверку пропускаем
        return True
    try:
        pairs = dict(parse_qsl(init_data, strict_parsing=True))
        received_hash = pairs.pop("hash", None)
        if not received_hash:
            return False
        check = "\n".join(f"{k}={pairs[k]}" for k in sorted(pairs))
        secret = hmac.new(b"WebAppData", BOT_TOKEN.encode(), hashlib.sha256).digest()
        calc = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(calc, received_hash)
    except Exception:
        return False


def _params_from_form(**kw) -> PumpJackParams:
    """Собирает PumpJackParams из полей формы с дефолтами."""
    def f(name, default):
        v = kw.get(name)
        return default if v in (None, "") else float(v)

    return PumpJackParams(
        stroke_length=f("stroke_length", 3.0),
        spm=f("spm", 6.0),
        crank_pitman_ratio=f("crank_pitman_ratio", 0.30),
        plunger_diam_mm=f("plunger_diam_mm", 38.0),
        pump_depth=f("pump_depth", 1200.0),
        rod_weight_air=f("rod_weight_air", 32.0),
        fluid_load=f("fluid_load", 24.0),
        cb_moment=f("cb_moment", 0.0),
        cb_phase=f("cb_phase", 0.0),
        motor_voltage=f("motor_voltage", 380.0),
        motor_cos_phi=f("motor_cos_phi", 0.82),
        motor_eff=f("motor_eff", 0.88),
        idle_current=f("idle_current", 0.0),
        torque_const=f("torque_const", 0.0),
        current_scale=f("current_scale", 1.0),
    )


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"Файл больше {MAX_FILE_MB} МБ.")
    if not data:
        raise HTTPException(400, "Пустой файл.")
    return data


# Единый список form-полей параметров СК (строки -> _params_from_form).
_PARAM_FIELDS = (
    "stroke_length", "spm", "crank_pitman_ratio", "plunger_diam_mm",
    "pump_depth", "rod_weight_air", "fluid_load", "cb_moment", "cb_phase",
    "motor_voltage", "motor_cos_phi", "motor_eff", "idle_current",
    "torque_const", "current_scale",
)


async def _prepare(file, init_data, form):
    """Общая подготовка: проверка подписи, чтение файла, сбор параметров."""
    if not verify_telegram_init_data(init_data):
        raise HTTPException(401, "Недействительная подпись Telegram.")
    data = await _read_upload(file)
    params = _params_from_form(**{k: form.get(k, "") for k in _PARAM_FIELDS})
    return data, params


@app.post("/api/records")
async def api_records(file: UploadFile = File(...), init_data: str = Form("")):
    """
    Список карт в файле. Для выгрузки БД токограмм возвращает все
    записи (дата-время, признак рабочей карты) — мини-апп даёт выбрать.
    Для простого CSV/Excel список пустой (карта одна).
    """
    if not verify_telegram_init_data(init_data):
        raise HTTPException(401, "Недействительная подпись Telegram.")
    data = await _read_upload(file)
    try:
        records = list_records_bytes(data, file.filename)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Ошибка обработки: {e}")
    return JSONResponse({"records": records})


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    init_data: str = Form(""),
    sample_rate: float = Form(50.0),
    record_index: int = Form(-1),
    stroke_length: str = Form(""), spm: str = Form(""),
    crank_pitman_ratio: str = Form(""), plunger_diam_mm: str = Form(""),
    pump_depth: str = Form(""), rod_weight_air: str = Form(""),
    fluid_load: str = Form(""), cb_moment: str = Form(""),
    cb_phase: str = Form(""), motor_voltage: str = Form(""),
    motor_cos_phi: str = Form(""), motor_eff: str = Form(""),
    idle_current: str = Form(""), torque_const: str = Form(""),
    current_scale: str = Form(""),
):
    """Загрузка токограммы -> JSON с динамограммой и диагнозом."""
    data, params = await _prepare(file, init_data, locals())
    try:
        t, I, one_cycle = read_current_bytes(data, file.filename,
                                             sample_rate, record_index)
        result = analyze(t, I, params, one_cycle=one_cycle)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Ошибка обработки: {e}")
    return JSONResponse(result)


@app.post("/api/render")
async def api_render(
    file: UploadFile = File(...),
    init_data: str = Form(""),
    sample_rate: float = Form(50.0),
    record_index: int = Form(-1),
    stroke_length: str = Form(""), spm: str = Form(""),
    crank_pitman_ratio: str = Form(""), plunger_diam_mm: str = Form(""),
    pump_depth: str = Form(""), rod_weight_air: str = Form(""),
    fluid_load: str = Form(""), cb_moment: str = Form(""),
    cb_phase: str = Form(""), motor_voltage: str = Form(""),
    motor_cos_phi: str = Form(""), motor_eff: str = Form(""),
    idle_current: str = Form(""), torque_const: str = Form(""),
    current_scale: str = Form(""),
):
    """То же, но возвращает PNG динамограммы (для скачивания)."""
    data, params = await _prepare(file, init_data, locals())
    try:
        t, I, one_cycle = read_current_bytes(data, file.filename,
                                             sample_rate, record_index)
        d = build_dynacard(t, I, params, one_cycle=one_cycle)
        label, conf, _ = classify_dynacard(d)
        png = render_png(d, label, conf)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Ошибка обработки: {e}")
    return Response(png, media_type="image/png")


@app.get("/health")
def health():
    return {"status": "ok"}


# Статика мини-аппа (index.html и т.д.) — отдаётся по корню.
_WEBAPP_DIR = os.path.join(os.path.dirname(__file__), "..", "webapp")
if os.path.isdir(_WEBAPP_DIR):
    app.mount("/", StaticFiles(directory=_WEBAPP_DIR, html=True), name="webapp")
