"""Воспроизводимые иллюстрации для отчёта. Предсказания читаются без правки."""
from pathlib import Path
from zipfile import ZipFile

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from filament_io import read_stack
from metrics import aggregate

INK, TEAL, ORANGE, VIOLET = "#132E45", "#087970", "#BA4A26", "#6343A9"
CYAN, GOLD, PINK = "#54FFDF", "#FFD454", "#FF85B2"
REAL = "motility_assay_sequence_01"


def line(ax, data, t, tid, color):
    part = data[(data.frame == t) & (data.track_id == tid)].sort_values("point_index")
    ax.plot(part.x, part.y, color=color, lw=2, solid_capstyle="round",
            path_effects=[effects.withStroke(linewidth=3.4, foreground="#101824")])


def gray(ax, image, limits, box, title):
    ax.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")
    x, y, side = box
    ax.set(xlim=(x,x+side), ylim=(y+side,y))
    ax.set_title(title, fontsize=11, loc="left", color=INK, fontweight="bold", pad=7)
    ax.set_axis_off()


def comparison(val):
    # Один и тот же способ соединения нитей, меняется только детектор.
    a = val[val.variant=="geometry"].set_index("detector").loc[["skeleton","hessian","ridge","fusion"]]
    b = val[val.detector=="fusion"].set_index("variant").loc[["nearest","geometry","boost","relaxed"]]
    fig, axes = plt.subplots(1,2,figsize=(11,3.55),layout="constrained")
    labels = [
        ["Обычный скелет","Гребни яркости","Восстановление резкости","Два детектора"],
        ["Ближайшая пара","Учёт формы","Бустинг на соседних кадрах","Итоговый трекер"]]
    for ax, table, names, title, var in zip(axes, [a,b], labels,
            ["F1 связей при одном трекере","IDF1 при одном детекторе"], ["link_f1","idf1"]):
        scores = table[var].to_numpy()*100
        for i,(name, score) in enumerate(zip(names,scores)):
            c = TEAL if i==3 else "#6A8194"
            ax.plot([64,score],[i,i],color=c,lw=3,solid_capstyle="round")
            ax.scatter(score,i,s=68,c=c,zorder=3)
            ax.text(64,i-.20,name,color=INK,fontsize=10,va="bottom")
            ax.text(score+1.1,i,f"{score:.2f}%",color=c,fontsize=10,va="center",weight="bold")
        ax.set(xlim=(63,100),ylim=(3.45,-.75),yticks=[],xticks=[65,75,85,95])
        ax.tick_params(length=0, colors="#637786")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title,loc="left",color=INK,weight="bold",fontsize=12,pad=12)
    return fig


def groups(scores):
    """Микрооценки групп и значения по отдельным записям."""
    specs = [("cell_density",[20,40,60],["20","40","60"],"Плотность"),
             ("cell_snr",[6,12,20],["6","12","20"],"Сигнал / шум"),
             ("speed_regime",["slow","fast"],["Медленно","Быстро"],"Движение")]
    fig, axes = plt.subplots(1,3,figsize=(11,3.45),layout="constrained",sharey=True)
    for ax, (field, keys, labels, title) in zip(axes,specs):
        names = []
        for i, (key, label) in enumerate(zip(keys,labels)):
            group = scores[scores[field]==key]
            y = group.link_f1.to_numpy()*100
            micro = aggregate(group.to_dict("records"))["link_f1"]*100
            ax.scatter(i+np.linspace(-.19,.19,len(y)),y,s=28,color="#9FACBA",alpha=.85)
            ax.scatter(i,micro,marker="D",s=74,color=TEAL,zorder=3,edgecolors="white")
            ax.text(i,81.7,f"{micro:.1f}%",ha="center",color=TEAL,weight="bold",fontsize=10)
            names.append(f"{label}\nn = {len(y)}")
        ax.set_xticks(range(len(keys)), names)
        ax.set(ylim=(80.5,99),xlim=(-.48,len(keys)-.52),yticks=[85,90,95])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E1E9EB")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelcolor=INK)
        ax.set_title(title,loc="left",color=INK,weight="bold",fontsize=12,pad=9)
    axes[0].set_ylabel("F1 связей, %",color=INK)
    return fig


def crossing():
    path = Path("synthetic/S0050.zip")
    stack = read_stack(path)
    with ZipFile(path) as z:
        with z.open("S0050/tracks.csv") as f:
            gt = pd.read_csv(f)
    pred = pd.read_csv("examples/S0050/tracks.csv")
    fig, axes = plt.subplots(2,3,figsize=(9,6.35),layout="constrained")
    limits = np.percentile(stack,[1,99.95])
    for column, (t, matched) in enumerate([(13,43),(14,94),(15,112)]):
        for row, title in enumerate([f"Кадр {t}   /   эталон № 44", f"Прогноз № {matched}"]):
            gray(axes[row,column], stack[t], limits, (95,15,100), title)
        for tid, color in [(20,CYAN),(44,GOLD)]:
            line(axes[0,column],gt,t,tid,color)
        for tid, color in [(43,GOLD),(94,CYAN),(112,PINK)]:
            line(axes[1,column],pred,t,tid,color)
    return fig


def real_jump():
    stack = read_stack(f"real/{REAL}.tif")
    data = pd.read_csv(f"examples/{REAL}/tracks.csv")
    limits = np.percentile(stack,[1,99.95])
    fig, axes = plt.subplots(1,3,figsize=(10,3.55),layout="constrained")
    for ax,t in zip(axes,[5,6,7]):
        gray(ax, stack[t], limits, (30,32,100), f"Кадр {t}   /   трек № 64")
        line(ax,data,t,64,GOLD)
    return fig


def stages():
    import detector
    from skimage.morphology import skeletonize
    s = read_stack("synthetic/S0050.zip")
    mask = detector._mask(s[10], "ridge")
    thin = skeletonize(mask)
    pred = pd.read_csv("examples/S0050/tracks.csv")
    fig, axes = plt.subplots(1,4,figsize=(11,3.15),layout="constrained")
    box = (263,215,143)
    limits = np.percentile(s,[1,99.95])
    for ax, im, lim, title in zip(axes, [s[10],mask,thin,s[10]],
            [limits,(0,1),(0,1),limits],
            ["Снимок","Маска первого метода","Скелет маски","Итоговые линии"]):
        gray(ax,im,lim,box,title)
    for i,tid in enumerate(pred.loc[pred.frame==10,"track_id"].unique()):
        line(axes[-1],pred,10,tid,[GOLD,CYAN,PINK][i%3])
    return fig
