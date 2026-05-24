"""
Отрисовка виртуальной динамограммы в PNG.

Картинка строится в высоком разрешении — в мини-аппе её можно
свободно масштабировать (zoom/pan на стороне фронтенда).
"""

import io
import matplotlib
matplotlib.use("Agg")                       # без дисплея — для сервера
import matplotlib.pyplot as plt

from .dynacard import DynacardResult
from .classifier import CLASS_DESCRIPTIONS


def render_png(d: DynacardResult, label: str, confidence: float,
               dpi: int = 200) -> bytes:
    """Возвращает PNG-байты динамограммы P(S)."""
    fig, ax = plt.subplots(figsize=(7.5, 6.0))

    # замкнутая петля
    S = list(d.S) + [d.S[0]]
    P = list(d.P) + [d.P[0]]
    ax.plot(S, P, color="#0b6e99", lw=2.0)
    ax.fill(S, P, color="#0b6e99", alpha=0.10)

    # линии экстремумов нагрузки
    ax.axhline(d.P_max, color="#c0392b", lw=0.8, ls="--", alpha=0.6)
    ax.axhline(d.P_min, color="#27ae60", lw=0.8, ls="--", alpha=0.6)

    ax.set_xlabel("Перемещение штока S, м")
    ax.set_ylabel("Нагрузка на штоке P, кН")
    ax.set_title(
        f"Виртуальная динамограмма\n"
        f"Класс «{label}» — {CLASS_DESCRIPTIONS.get(label, '')}  "
        f"(уверенность {confidence*100:.0f} %)",
        fontsize=11,
    )
    ax.grid(True, alpha=0.25)

    txt = (f"Pmax = {d.P_max:.1f} кН   Pmin = {d.P_min:.1f} кН\n"
           f"Ход = {d.stroke_observed:.2f} м   "
           f"Работа = {d.work_area:.1f} кН·м\n"
           f"Полнота карты = {d.card_fullness:.2f}")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return buf.read()
