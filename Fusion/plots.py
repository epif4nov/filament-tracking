"""Показ результатов без ручного исправления предсказаний."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np

from filament_io import keypoints

PALETTE = ("#40F4CA", "#FF9A75", "#BEB0FF", "#54CFFF", "#FFD85C", "#FC99CB")
INK = "#143049"


def panel(ax, image, limits, title):
    ax.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")
    ax.set_title(title, fontsize=11, loc="left", color=INK, fontweight="bold", pad=8)
    ax.set_axis_off()


def strokes(ax, frame, color=None, ids=False):
    labels = []
    for tid, line in frame.items():
        c = color or PALETTE[(tid-1) % len(PALETTE)]
        ax.plot(*line.T, color=c, linewidth=1.3,
                path_effects=[effects.withStroke(linewidth=2.3, foreground="#101820")])
        if ids:
            x, y = keypoints(line)[1]
            # Подписи на одной высоте не должны сливаться в общий номер.
            for dx, dy in [(9,-11),(-11,-11),(10,13),(-10,13),(0,-23),(0,23),(24,0),(-24,0)]:
                w, h = ax.images[0].get_size()[::-1]
                u, v = np.clip(x+dx, 12, w-12), np.clip(y+dy, 9, h-9)
                if all(abs(a-u)>24 or abs(b-v)>14 for a,b in labels):
                    break
            labels.append((u,v))
            ax.annotate(str(tid), (x,y), xytext=(u,v), textcoords="data",
                        ha="center", va="center", color="white", fontsize=7, clip_on=True,
                        path_effects=[effects.withStroke(linewidth=1.8, foreground="#121922")])


def preview(stack, frames, name, path, t=None, truth=None):
    """На правой панели пунктир отсутствует — показываем только непрерывную историю."""
    t = min(len(stack)-1, len(stack)//3 if t is None else t)
    limits = np.percentile(stack, (1, 99.95))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.65), layout="constrained")
    panel(axes[0], stack[t], limits, f"{name}   /   кадр {t}")
    if truth is not None:
        panel(axes[1], stack[t], limits, f"Эталон   /   {len(truth)} нитей")
        strokes(axes[1], truth, "#4FF5DF")
    else:
        panel(axes[1], stack[t], limits, f"Найдено нитей   /   {len(frames[t])}")
        strokes(axes[1], frames[t], "#4FF5DF")
    panel(axes[2], stack[t], limits, "Номера и путь середины")
    strokes(axes[2], frames[t], ids=True)
    for tid in frames[t]:
        centers = []
        for j in range(t, max(-1, t-6), -1):
            if tid not in frames[j]:
                break
            centers.append(keypoints(frames[j][tid])[1])
        if len(centers) >= 2:
            axes[2].plot(*np.array(centers).T, ".-", lw=.75, markersize=2, color="#FAFEFF")
    for ax in axes:
        ax.set_xlim(-.5, stack.shape[2]-.5)
        ax.set_ylim(stack.shape[1]-.5, -.5)
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=120, facecolor="white", bbox_inches="tight")
    plt.close(fig)
