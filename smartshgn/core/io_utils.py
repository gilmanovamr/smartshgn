"""
Чтение токограммы и сохранение результата.

Поддерживаются ДВА формата входа
--------------------------------
1. Простая таблица CSV/TXT/XLSX:
     - 2 столбца  -> время и ток;
     - 1 столбец  -> только ток (время по sample_rate).
   Разделитель и десятичный знак определяются автоматически.

2. Выгрузка БД токограмм (реальный формат СКАДА).
   Шапка:  id,datetime,well_tag,tokogramm
   Каждая строка = ОДНА карта: id, дата-время, тег скважины и сама
   токограмма как список значений тока через ТАБУЛЯЦИЮ (обычно 512
   отсчётов = один полный цикл насоса).
   Файл может содержать тысячи карт — выбирается одна по индексу.

Исправленный баг прошлой версии: `line.replace(",",".").split(",")`
ломал разбор файлов с запятой-разделителем. Теперь чтение устойчивое.
"""

import io
import csv
import numpy as np
import pandas as pd

from .dynacard import DynacardResult

_T_KEYS = ("t", "time", "время", "sec", "секунд", "ms", "timestamp")
_I_KEYS = ("i", "current", "ток", "ампер", "amp", "ia", "current_a")
_SEPARATORS = (";", "\t", ",", r"\s+")


# ==========================================================================
#  Формат 2: выгрузка БД токограмм (одна строка = одна карта)
# ==========================================================================
def _looks_like_tokogramm_db(text: str) -> bool:
    """Распознаёт выгрузку БД: шапка с tokogramm или строки id,dt,tag,<табы>."""
    head = text[:4000].lower()
    if "tokogramm" in head or "токограмм" in head:
        return True
    # эвристика: первая содержательная строка -> 3 запятые, потом много табов
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(",", 3)
        if len(parts) == 4 and parts[3].count("\t") >= 16:
            return True
        return False
    return False


def parse_tokogramm_db(text: str) -> list:
    """
    Разбирает выгрузку БД. Возвращает список записей:
        {index, datetime, well_tag, current (np.ndarray)}
    """
    records = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(",", 3)
        if len(parts) < 4:
            continue
        rid, dt, tag, toko = parts
        # пропускаем строку-заголовок
        if not rid.strip().lstrip("-").isdigit():
            continue
        vals = []
        for v in toko.split("\t"):
            v = v.strip()
            if not v:
                continue
            try:
                vals.append(float(v.replace(",", ".")))
            except ValueError:
                pass
        if len(vals) >= 16:
            arr = np.asarray(vals, dtype=float)
            amp = float(arr.max() - arr.min())
            records.append({
                "index": len(records),
                "datetime": dt.strip(),
                "well_tag": tag.strip(),
                "current": arr,
                "amplitude": amp,
                "valid": amp >= 5.0,            # «мёртвые» карты (СК стоял) отсеиваем
            })
    if not records:
        raise ValueError("Выгрузка БД токограмм не содержит корректных карт.")
    return records


def list_records_bytes(data: bytes, filename: str) -> list:
    """
    Список карт в файле (для выбора пользователем в мини-аппе).
    Для простого CSV/Excel возвращает пустой список (карта одна).
    """
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return []
    text = data.decode("utf-8-sig", errors="replace")
    if not _looks_like_tokogramm_db(text):
        return []
    recs = parse_tokogramm_db(text)
    return [{"index": r["index"], "datetime": r["datetime"],
             "well_tag": r["well_tag"], "n_samples": int(len(r["current"])),
             "amplitude": round(r["amplitude"], 1), "valid": bool(r["valid"])}
            for r in recs]


def _select_record(recs: list, record_index: int) -> dict:
    """Выбирает карту: при record_index=-1 — последняя РАБОЧАЯ (не «мёртвая»)."""
    if record_index == -1:
        valid = [r for r in recs if r["valid"]]
        if valid:
            return valid[-1]
        return recs[-1]
    try:
        return recs[record_index]
    except IndexError:
        raise ValueError(f"Карта №{record_index} не найдена "
                         f"(всего карт: {len(recs)}).")


# ==========================================================================
#  Формат 1: простая таблица CSV/TXT/XLSX
# ==========================================================================
def _pick_columns(df: pd.DataFrame):
    """Определяет, какие столбцы — время и ток."""
    cols = list(df.columns)
    lower = [str(c).strip().lower() for c in cols]
    t_idx = next((i for i, n in enumerate(lower)
                  if any(k in n for k in _T_KEYS)), None)
    i_idx = next((i for i, n in enumerate(lower)
                  if any(k in n for k in _I_KEYS)), None)
    if len(cols) == 1:
        return None, 0
    if t_idx is None and i_idx is None:
        return 0, 1
    if i_idx is None:
        i_idx = 1 if t_idx == 0 else 0
    if t_idx is None:
        t_idx = 0 if i_idx != 0 else 1
    return t_idx, i_idx


def _numeric_score(df: pd.DataFrame):
    if df is None or df.empty or df.shape[1] == 0:
        return (0, 0)
    num = df.apply(pd.to_numeric, errors="coerce")
    good = [c for c in num.columns if num[c].notna().mean() > 0.8]
    if not good:
        return (0, 0)
    return (len(good), int(num[good].dropna(how="any").shape[0]))


def _parse_text_table(text: str) -> pd.DataFrame:
    """Перебирает разделители и десятичный знак, выбирает лучший разбор."""
    best, best_score = None, (0, 0)
    for sep in _SEPARATORS:
        for decimal in (".", ","):
            if sep == "," and decimal == ",":
                continue
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep,
                                 engine="python", decimal=decimal)
            except Exception:
                continue
            score = _numeric_score(df)
            if score > best_score:
                best, best_score = df, score
    if best is None or best_score[0] == 0:
        raise ValueError("Не удалось распознать таблицу: проверьте формат файла.")
    return best


def _finalize(df: pd.DataFrame, sample_rate: float):
    """Из «сырого» DataFrame делает (t, I)."""
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all", axis=1)
    df = df.dropna(how="any")
    if df.empty:
        raise ValueError("Файл не содержит числовых данных.")
    t_idx, i_idx = _pick_columns(df)
    arr = df.to_numpy(dtype=float)
    if t_idx is None:
        I = arr[:, i_idx]
        t = np.arange(len(I)) / sample_rate
    else:
        t = arr[:, t_idx]
        I = arr[:, i_idx]
        d = np.diff(t)
        if len(d) and np.median(d) > 50:        # время в мс -> с
            t = t / 1000.0
    t, I = t.astype(float), I.astype(float)
    if len(I) < 8:
        raise ValueError("Слишком мало точек в токограмме для анализа.")
    return t, I


# ==========================================================================
#  Единые точки входа
# ==========================================================================
def read_current_bytes(data: bytes, filename: str, sample_rate: float = 50.0,
                        record_index: int = -1):
    """
    Читает токограмму из загруженного файла (байты).

    Возвращает (t, I, one_cycle):
        one_cycle=True  — запись = один полный цикл (формат БД токограмм);
        one_cycle=False — обычная непрерывная запись.

    record_index — какую карту брать из выгрузки БД (по умолчанию -1,
    последняя/самая свежая). Для простого CSV игнорируется.
    """
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
        t, I = _finalize(df, sample_rate)
        return t, I, False

    text = data.decode("utf-8-sig", errors="replace")

    if _looks_like_tokogramm_db(text):
        recs = parse_tokogramm_db(text)
        rec = _select_record(recs, record_index)
        I = rec["current"]
        if float(I.max() - I.min()) < 5.0:
            raise ValueError("Выбранная карта «пустая» (станок-качалка стоял, "
                             "ток без колебаний). Выберите другую запись.")
        t = np.arange(len(I), dtype=float) / sample_rate   # номинально
        return t, I, True

    df = _parse_text_table(text)
    t, I = _finalize(df, sample_rate)
    return t, I, False


def read_current(path: str, sample_rate: float = 50.0, record_index: int = -1):
    """Версия read_current_bytes для файла на диске (CLI)."""
    name = path.lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
        t, I = _finalize(df, sample_rate)
        return t, I, False
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    if _looks_like_tokogramm_db(text):
        recs = parse_tokogramm_db(text)
        rec = _select_record(recs, record_index)
        I = rec["current"]
        if float(I.max() - I.min()) < 5.0:
            raise ValueError("Выбранная карта «пустая» (станок-качалка стоял).")
        t = np.arange(len(I), dtype=float) / sample_rate
        return t, I, True
    df = _parse_text_table(text)
    t, I = _finalize(df, sample_rate)
    return t, I, False


def save_dynacard_csv(path: str, d: DynacardResult, label: str):
    """Сохраняет точки динамограммы и характеристики в CSV."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["# Виртуальная динамограмма (СмартШГН)"])
        w.writerow(["# Класс неисправности", label])
        w.writerow(["# Pmax_kN", f"{d.P_max:.3f}"])
        w.writerow(["# Pmin_kN", f"{d.P_min:.3f}"])
        w.writerow(["# Work_kN_m", f"{d.work_area:.4f}"])
        w.writerow(["# CardFullness", f"{d.card_fullness:.4f}"])
        w.writerow(["# CounterbalanceMoment_kN_m", f"{d.cb_moment_used:.3f}"])
        w.writerow(["S_m", "P_kN"])
        for s, p in zip(d.S, d.P):
            w.writerow([f"{s:.5f}", f"{p:.4f}"])
