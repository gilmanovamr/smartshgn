"""
Сборка виртуальной динамограммы P(S) из токограммы I(t).

ФИЗИЧЕСКИ КОРРЕКТНАЯ ЦЕПОЧКА (исправление прототипа)
----------------------------------------------------
    t  -> θ            угол кривошипа (kinematics.crank_angle)
    θ  -> S(θ)         положение штока  (kinematics.position)
    θ  -> TF(θ)        передаточная функция момента (kinematics.torque_factor)
    I  -> T_дв         момент двигателя (electrical.current_to_motor_torque)
    θ  -> T_прот       момент противовесов  (синусоида)

Баланс моментов на валу кривошипа (установившийся режим, инерцией
пренебрегаем):

        T_дв(θ) + T_прот(θ) - P(θ)·TF(θ) = 0
   =>   P(θ) = ( T_дв(θ) + T_прот(θ) ) / TF(θ)

Знаки: TF>0 на ходе вверх (нагрузка мешает двигателю),
       TF<0 на ходе вниз (опускающиеся штанги помогают вращению).

В мёртвых точках TF -> 0, деление неустойчиво — эти участки
маскируются и P восстанавливается интерполяцией по углу (что даёт
характерные почти-вертикальные линии нагрузки на карте).

ЧЕГО ПОКА НЕТ (для продуктовой версии)
--------------------------------------
* Это ПОВЕРХНОСТНАЯ динамограмма. Атлас неисправностей а–м строится
  по ГЛУБИННОЙ (плунжерной) карте. Переход поверхность->глубина —
  решение волнового уравнения колонны штанг (метод Гиббса). Без него
  диагнозы по форме носят ориентировочный характер.
* Инерционный момент возвратно-поступательных масс (заметен при
  высоких SPM) не учитывается.
* Знак момента по току не восстанавливается (рекуперация на ходе
  вниз) — нужен сигнал мгновенной/активной мощности.
"""

from dataclasses import dataclass, replace
import numpy as np

from .kinematics import (PumpJackParams, crank_angle, position,
                         torque_factor, buoyant_rod_weight)
from .electrical import current_to_motor_torque, estimate_idle_current
from .signal_sync import (resample_uniform, refine_period, find_upstroke_phase,
                          extract_one_cycle)


@dataclass
class DynacardResult:
    S: np.ndarray              # м, положение штока (точки замкнутой петли)
    P: np.ndarray              # кН, нагрузка на полированном штоке
    theta: np.ndarray          # рад, угол кривошипа
    P_max: float
    P_min: float
    stroke_observed: float     # м, наблюдаемый ход
    work_area: float           # кН·м, работа за цикл (площадь петли)
    card_fullness: float       # 0..1, КОЭФФИЦИЕНТ ПОЛНОТЫ КАРТЫ
                               # (НЕ коэффициент наполнения насоса!)
    cb_moment_used: float      # кН·м, применённый момент противовесов
    notes: tuple = ()          # предупреждения пайплайна


def _polygon_area(S: np.ndarray, P: np.ndarray) -> float:
    """Площадь замкнутой кривой (формула шнурка/гаусса)."""
    return 0.5 * abs(np.dot(S, np.roll(P, -1)) - np.dot(P, np.roll(S, -1)))


def _smooth_periodic(x: np.ndarray, frac: float) -> np.ndarray:
    """
    Круговое сглаживание периодического сигнала окном Ханна.

    Реальная токограмма из СКАДА квантована (ступеньки АЦП) и шумит;
    резкие ступеньки тока после деления на малую передаточную функцию
    дают нефизичные всплески на карте. Лёгкое сглаживание (несколько
    процентов периода) убирает их, не трогая диагностическую форму.
    """
    n = len(x)
    w = max(3, int(round(frac * n)) | 1)          # нечётная ширина окна
    if w >= n or w < 3:
        return x
    win = np.hanning(w)
    win /= win.sum()
    ext = np.concatenate([x[-w:], x, x[:w]])      # периодическое продолжение
    sm = np.convolve(ext, win, mode="same")
    return sm[w:w + n]


def _invert_to_load(theta, I_th, p, cb_moment):
    """
    P(θ) из баланса моментов: P = (T_дв + T_прот) / TF.

    Возвращает (S, P, TF, valid). В зоне мёртвых точек TF -> 0, деление
    неустойчиво — такие точки помечаются valid=False и в сборку карты
    не идут (там карта достраивается вертикальными линиями нагружения).
    """
    S = position(theta, p)
    TF = torque_factor(theta, p)
    T_motor = current_to_motor_torque(I_th, p)
    T_cb = cb_moment * np.sin(theta - p.cb_phase)
    num = T_motor + T_cb

    tf_thresh = 0.25 * np.max(np.abs(TF))          # зона мёртвых точек
    valid = np.abs(TF) > tf_thresh

    P = np.full_like(theta, np.nan)
    P[valid] = num[valid] / TF[valid]
    return S, P, TF, valid


def _branch(S, P, mask, s_lo, s_hi, n_grid):
    """
    Одна ветвь карты (ход вверх или вниз) на равномерной сетке S.

    Точки вне [s_lo, s_hi] — это зона мёртвых точек, где инверсия ещё
    раздувает нагрузку; они ОТБРАСЫВАЮТСЯ из исходных данных, чтобы не
    портить интерполяцию у краёв (иначе на карте появляются «крючки»).
    """
    s, q = S[mask], P[mask]
    good = np.isfinite(q) & (s >= s_lo) & (s <= s_hi)
    s, q = s[good], q[good]
    if len(s) < 3:
        return None
    order = np.argsort(s)
    s, q = s[order], q[order]
    s, idx = np.unique(s, return_index=True)       # монотонная ось S
    q = q[idx]
    grid = np.linspace(s_lo, s_hi, n_grid)
    return np.interp(grid, s, q)


def _assemble_card(S, P, TF, valid, n_grid=260, trim=0.11):
    """
    Собирает ЧИСТУЮ замкнутую карту из двух ветвей — ходов вверх и вниз.

    Знак TF задаёт ход: TF>0 — вверх, TF<0 — вниз. От устойчивого
    диапазона перемещения отсекается доля trim С КАЖДОГО КРАЯ (именно
    доля от ДИАПАЗОНА S, а не перцентиль — у мёртвых точек плотность
    точек высокая, и перцентиль обрезал бы недостаточно). Ветви
    соединяются вертикальными линиями нагружения/разгрузки, и весь
    контур слегка сглаживается — углы получаются аккуратно скруглёнными,
    как на реальных динамограммах, без острых «игл».

    Возвращает (S_card, P_card) — замкнутый контур.
    """
    up = valid & (TF > 0)
    down = valid & (TF < 0)
    if up.sum() < 6 or down.sum() < 6:
        good = np.isfinite(P)
        return S[good], np.nan_to_num(P[good])

    # диапазон, где ОБЕ ветви устойчивы, и обрезка доли trim от диапазона
    lo = max(S[up].min(), S[down].min())
    hi = min(S[up].max(), S[down].max())
    span = hi - lo
    if span < 1e-6:
        good = np.isfinite(P)
        return S[good], np.nan_to_num(P[good])
    s_lo = lo + trim * span
    s_hi = hi - trim * span

    P_up = _branch(S, P, up, s_lo, s_hi, n_grid)
    P_down = _branch(S, P, down, s_lo, s_hi, n_grid)
    if P_up is None or P_down is None:
        good = np.isfinite(P)
        return S[good], np.nan_to_num(P[good])

    # лёгкая защитная отсечка остаточных выбросов
    both = np.concatenate([P_up, P_down])
    clip_lo, clip_hi = np.percentile(both, [1.0, 99.0])
    P_up = np.clip(P_up, clip_lo, clip_hi)
    P_down = np.clip(P_down, clip_lo, clip_hi)

    # сглаживание каждой ветви (волнистые, но без зазубрин)
    P_up = _smooth_periodic(P_up, 0.07)
    P_down = _smooth_periodic(P_down, 0.07)

    grid = np.linspace(s_lo, s_hi, n_grid)
    # замкнутый контур: вверх по ветви up, вниз по ветви down
    S_card = np.concatenate([grid, grid[::-1]])
    P_card = np.concatenate([P_up, P_down[::-1]])

    # лёгкое сглаживание всего контура — скругляет углы у мёртвых точек
    S_card = _smooth_periodic(S_card, 0.015)
    P_card = _smooth_periodic(P_card, 0.015)
    return S_card, P_card


def estimate_counterbalance(theta, I_th, p) -> float:
    """
    Оценивает момент противовесов так, чтобы СРЕДНЯЯ нагрузка на ходе
    ВНИЗ совпала с весом штанг в жидкости (архимедова поправка).

    Линейность по cb_moment позволяет решить задачу аналитически,
    без итераций: mean(P_вниз) = A + cb_moment·B.

    Важно: подбирается только УРОВЕНЬ противовеса, форма карты не
    «выпрямляется» — диагностические особенности (газ, удар) остаются.
    Фазу cb_phase лучше задавать из паспорта (угол установки грузов).
    """
    TF = torque_factor(theta, p)
    tf_thresh = 0.08 * np.max(np.abs(TF))
    down = (TF < -tf_thresh)                       # участок хода вниз
    if down.sum() < 3:
        return 0.0

    T_motor = current_to_motor_torque(I_th, p)
    sin_term = np.sin(theta - p.cb_phase)

    A = np.mean(T_motor[down] / TF[down])
    B = np.mean(sin_term[down] / TF[down])
    if abs(B) < 1e-9:
        return 0.0

    target = buoyant_rod_weight(p)                 # ожидаемая нижняя линия
    cb = (target - A) / B
    # ограничение разумным диапазоном
    cb_cap = 5.0 * np.max(np.abs(T_motor))
    return float(np.clip(cb, -cb_cap, cb_cap))


def build_dynacard(t: np.ndarray, I: np.ndarray, p: PumpJackParams,
                   n_points: int = 361, one_cycle: bool = False,
                   smooth_frac: float = 0.03) -> DynacardResult:
    """
    Главная функция: токограмма (t, I) + параметры -> DynacardResult.

    one_cycle=True — запись пришла из выгрузки БД токограмм (короткий
    замер с НЕСКОЛЬКИМИ качаниями). Период качания определяется
    автокорреляцией, все целые циклы усредняются в один чистый цикл.
    """
    notes = []
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    if len(I) < 16:
        raise ValueError("Слишком короткая запись токограммы (<16 точек).")

    if one_cycle:
        # Запись БД: несколько циклов -> выделяем один усреднённый.
        I_cyc = extract_one_cycle(I)
        notes.append("Из записи выделен один усреднённый цикл "
                     "(период найден автокорреляцией).")
    else:
        # 1. равномерная сетка
        n_raw = max(len(t), 720)
        t_u, I_u = resample_uniform(t, I, n_raw)

        # 2. период двойного хода
        T_c = refine_period(t_u, I_u, p)
        fs = (n_raw - 1) / (t_u[-1] - t_u[0])
        n_cycle = int(round(T_c * fs))

        # 3. последний полный цикл
        if 16 <= n_cycle <= n_raw:
            I_cyc = I_u[-n_cycle:]
        else:
            I_cyc = I_u
            notes.append("Период цикла не выделен — взята вся запись.")

    # 4. ток на равномерной сетке угла θ∈[0,2π)
    theta = np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)
    theta_raw = np.linspace(0.0, 2 * np.pi, len(I_cyc), endpoint=False)
    I_th = np.interp(theta, theta_raw, I_cyc, period=2 * np.pi)

    # 4a. лёгкое круговое сглаживание (квантование/шум СКАДА)
    if smooth_frac > 0.0:
        I_th = _smooth_periodic(I_th, smooth_frac)

    # 5. ток холостого хода
    if p.idle_current <= 0.0:
        p = replace(p, idle_current=estimate_idle_current(I_th))
        notes.append(f"I_хх оценён автоматически: {p.idle_current:.2f} А.")

    # 6. фазовая привязка: ход вверх <-> участок большего тока
    phi = find_upstroke_phase(theta, I_th)
    crank = theta + phi

    # 7. момент противовесов
    cb = p.cb_moment if p.cb_moment != 0.0 else estimate_counterbalance(crank, I_th, p)
    if p.cb_moment == 0.0:
        notes.append(f"Момент противовесов оценён: {cb:.1f} кН·м.")

    # 8. инверсия к нагрузке + сборка чистой замкнутой карты по ветвям
    S_theta, P_theta, TF, valid = _invert_to_load(crank, I_th, p, cb)
    S, P = _assemble_card(S_theta, P_theta, TF, valid)
    theta_card = np.linspace(0.0, 2 * np.pi, len(S), endpoint=False)

    # 9. метрики
    P_max, P_min = float(np.nanmax(P)), float(np.nanmin(P))
    stroke_obs = float(S.max() - S.min())
    area = float(_polygon_area(S, P))
    bbox = (P_max - P_min) * stroke_obs
    fullness = float(np.clip(area / bbox, 0.0, 1.0)) if bbox > 1e-6 else 0.0

    return DynacardResult(
        S=S, P=P, theta=theta_card,
        P_max=P_max, P_min=P_min,
        stroke_observed=stroke_obs,
        work_area=area, card_fullness=fullness,
        cb_moment_used=float(cb), notes=tuple(notes),
    )
