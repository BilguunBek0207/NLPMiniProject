"""Draw the three figures of the report from the tables in results/. The first one is also drawn in Mongolian.

Run:  .venv/Scripts/python src/figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS, ROOT

INK, SOFT, GRID, AXIS, COLOURS = "#191919", "#666666", "#e7e7e7", "#c2c2c2", ("#257de0", "#f47230", "#00b894")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": AXIS})


def finish(fig, ax, title, name, grid):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.savefig(ROOT / "report" / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


MONGOLIAN = ["Greedy (хэлний загваргүй)", "Greedy + зөв бичгийн толь", "Beam search, хэлний загваргүй", "Beam + үсгийн n-gram", "Beam + үгийн n-gram", "Beam + хоёр n-gram",
             "Beam + GPT, n-gram-гүй", "Хоёр n-gram + GPT", "Хоёр n-gram + GPT + өмнөх өгүүлбэр", "Төгс сонголт, хэлний загваргүй 50 хувилбараас", "Төгс сонголт, хоёр n-gram-ын 50 хувилбараас"]


def methods(mongolian=False):
    t = pd.read_csv(RESULTS / "test_results.csv").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hlines(t.index, t["WER low"], t["WER high"], color=COLOURS[0], linewidth=2, alpha=0.45)
    ax.scatter(t.WER, t.index, s=64, color=COLOURS[0], edgecolor="white", linewidth=1.5, zorder=3)
    for i, row in t.iterrows():
        ax.annotate(f"{row.WER:.1f}", (row["WER high"], i), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_yticks(t.index, MONGOLIAN[::-1] if mongolian else t.method, color=INK)
    if mongolian:
        ax.set_xlabel("Буруу үг, % (WER, бага байх тусам сайн). Зураас: 95%-ийн муж")
        finish(fig, ax, "Туршилтын өгөгдөл: арга бүрийн буруу үгийн хувь", "figure_methods_mn", "x")
    else:
        ax.set_xlabel("Wrong words, % (WER, lower is better). Lines: 95% range over talks")
        finish(fig, ax, "Test set: wrong words for every method", "figure_methods", "x")


def fixed():
    t = pd.read_csv(RESULTS / "why_fixed_and_broken.csv").iloc[1:].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(t.index + 0.19, t.fixed, 0.34, color=COLOURS[0], label="Wrong words fixed")
    ax.barh(t.index - 0.19, t.broken, 0.34, color=COLOURS[1], label="Right words broken")
    for i, row in t.iterrows():
        ax.annotate(row.fixed, (row.fixed, i + 0.19), xytext=(4, 0), textcoords="offset points", va="center")
        ax.annotate(row.broken, (row.broken, i - 0.19), xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_yticks(t.index, t.method, color=INK)
    ax.set_xlabel("Words in the test set, compared with greedy decoding")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.3), ncols=2)
    finish(fig, ax, "Every method fixes some words and breaks others", "figure_fixed_and_broken", "x")


def text_size():
    t = pd.read_csv(RESULTS / "why_text_size.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for colour, (kind, name) in zip(COLOURS, (("char", "Letter n-gram"), ("word", "Word n-gram"))):
        rows = t[t.model == kind]
        ax.plot(rows["share of the text"] * 100, rows.WER, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=name)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100], ["1%", "10%", "100%"])
    ax.minorticks_off()
    ax.set_xlabel("Share of the training text")
    ax.set_ylabel("Wrong words, % (dev)")
    ax.legend(frameon=False)
    finish(fig, ax, "More text makes the n-grams better", "figure_text_size", "y")


if __name__ == "__main__":
    for draw in (methods, fixed, text_size):
        draw()
    methods(mongolian=True)
