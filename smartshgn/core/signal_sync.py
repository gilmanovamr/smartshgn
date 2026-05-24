"""
Синхронизация токограммы с углом кривошипа.

Проблема прототипа: S(t) генерировалось кинематикой из «своего»
времени, а I(t) бралось из файла. Их фазы и периоды никак не
связывались, поэтому петля P(S) выходила повёрнутой случайно.

Здесь решаются две задачи:
  1. Найти период двойного хода в записи (по известному SPM или
     уточнить автокорреляцией).
  2. Определить фазовый сдвиг так, чтобы ход ВВЕРХ кинематики
     совпал с участком записи, где двигатель грузится сильнее.
"""

import numpy as np
from .kinematics import PumpJackParams


def resample_uniform(t: np.ndarray, I: np.ndarray, n: int):
    """Приводит сигнал к равномерной временной сетке из n точек."""
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    order = np.argsort(t)
    t, I = t[order], I[order]
    t_u = np.linspace(t[0], t[-1], n)
    return t_u, np.interp(t_u, t, I)


def refine_period(t: np.ndarray, I: np.ndarray, p: PumpJackParams) -> float:
    """
    Уточняет период двойного хода (с) автокорреляцией вокруг
    значения 60/SPM. Если автокорреляция неинформативна — возвращает
    номинальный период по SPM.
    """
    nominal = p.cycle_period()
    if len(t) < 8:
        return nominal
    fs = (len(t) - 1) / (t[-1] - t[0])          # частота дискретизации
    x = I - I.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo = int(0.6 * nominal * fs)
    hi = int(1.6 * nominal * fs)
    lo, hi = max(lo, 2), min(hi, len(ac) - 1)
    if hi <= lo:
        return nominal
    lag = lo + int(np.argmax(ac[lo:hi]))
    return lag / fs


def find_upstroke_phase(theta: np.ndarray, I_cycle: np.ndarray) -> float:
    """
    Подбирает фазовый сдвиг φ так, чтобы половина оборота с большим
    током (ход вверх — двигатель поднимает штанги + жидкость)
    приходилась на θ∈(0, π), где кинематика даёт рост S.

    Возвращает φ (рад), который нужно прибавить к углу.
    """
    theta_mod = np.mod(theta, 2 * np.pi)
    best_phi, best_score = 0.0, -np.inf
    for phi in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        th = np.mod(theta_mod + phi, 2 * np.pi)
        up = th < np.pi                       # ожидаемый ход вверх
        if up.sum() == 0 or (~up).sum() == 0:
            continue
        # ток на «вверх» должен быть выше, чем на «вниз»
        score = I_cycle[up].mean() - I_cycle[~up].mean()
        if score > best_score:
            best_score, best_phi = score, phi
    return best_phi


def extract_one_cycle(I: np.ndarray, n_out: int = 512) -> np.ndarray:
    """
    Из короткой записи с НЕСКОЛЬКИМИ циклами насоса выделяет ОДИН
    усреднённый период.

    Зачем: одна запись в выгрузке БД токограмм — это не один цикл, а
    короткий замер на ~минуту, куда попадает несколько полных качаний
    (от 4 до 10, зависит от числа качаний в минуту). Если развернуть
    всю запись на один оборот кривошипа, циклы накладываются друг на
    друга и карта получается «многогорбой».

    Период ищется автокорреляцией (SPM не нужен). Все целые циклы в
    записи усредняются — это и использует ВСЮ запись, и давит шум и
    квантование СКАДА (шум падает в корень из числа циклов).

    Возвращает массив длины n_out — один чистый представительный цикл.
    """
    I = np.asarray(I, dtype=float)
    n = len(I)
    if n < 16:
        return I.copy()

    x = I - I.mean()
    ac = np.correlate(x, x, mode="full")[n - 1:]
    if ac[0] <= 0:
        return I.copy()
    ac = ac / ac[0]

    # период ищем как максимум автокорреляции в диапазоне lag ∈ [n/40, n/2]
    lo = max(4, n // 40)
    hi = max(lo + 2, n // 2)
    seg = ac[lo:hi]
    if len(seg) < 2:
        return I.copy()
    lag = lo + int(np.argmax(seg))

    # уточнение положения пика параболой по трём точкам
    if 1 <= lag < len(ac) - 1:
        y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            lag = lag + 0.5 * (y0 - y2) / denom
    period = float(lag)

    k = int(n // period)                 # число целых циклов в записи
    if k < 1:
        return I.copy()

    # усреднение k циклов; каждый ресемплится на n_out точек
    idx = np.arange(n, dtype=float)
    acc = np.zeros(n_out)
    for j in range(k):
        start = j * period
        grid = np.linspace(start, start + period, n_out, endpoint=False)
        acc += np.interp(grid, idx, I)
    return acc / k
