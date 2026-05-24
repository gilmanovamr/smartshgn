"""
Единая точка входа: токограмма + параметры -> результат анализа.
Используется и бэкендом мини-аппа, и CLI.
"""

import numpy as np
from .kinematics import PumpJackParams
from .dynacard import build_dynacard
from .classifier import classify_dynacard, CLASS_DESCRIPTIONS


def analyze(t: np.ndarray, I: np.ndarray, params: PumpJackParams,
            one_cycle: bool = False) -> dict:
    """
    Возвращает словарь, готовый к сериализации в JSON:
        S, P            — точки динамограммы (списки)
        metrics         — характеристики карты
        diagnosis       — класс, описание, уверенность, top-3
        notes           — предупреждения пайплайна

    one_cycle=True — токограмма уже содержит ровно один полный цикл
    (формат БД токограмм: одна строка = одна карта).
    """
    d = build_dynacard(t, I, params, one_cycle=one_cycle)
    label, conf, top3 = classify_dynacard(d)

    return {
        "S": [round(float(x), 5) for x in d.S],
        "P": [round(float(x), 4) for x in d.P],
        "metrics": {
            "P_max_kN": round(d.P_max, 3),
            "P_min_kN": round(d.P_min, 3),
            "amplitude_kN": round(d.P_max - d.P_min, 3),
            "stroke_m": round(d.stroke_observed, 4),
            "work_kN_m": round(d.work_area, 4),
            "card_fullness": round(d.card_fullness, 4),
            "counterbalance_kN_m": round(d.cb_moment_used, 3),
        },
        "diagnosis": {
            "label": label,
            "description": CLASS_DESCRIPTIONS[label],
            "confidence": round(conf, 4),
            "top3": [
                {"label": k, "description": CLASS_DESCRIPTIONS[k],
                 "probability": round(v, 4)}
                for k, v in top3
            ],
        },
        "notes": list(d.notes),
    }
