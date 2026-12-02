"""Infographic + animation for tinyml-edge-lab. Numbers from results/*.csv; animation is drawn from accuracy.csv (mean of seeds)."""
import os, sys, csv, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from media_kit import *
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
rows = list(csv.DictReader(open(os.path.join(RES, "accuracy.csv"))))
acc = collections.defaultdict(list)
for r in rows: acc[(r["test"], r["method"], int(r["bits"]))].append(100 * float(r["acc"]))
m = lambda t, meth, b: float(np.mean(acc[(t, meth, b)]))
NOISE = "shifted(noise x2)"
fp = list(csv.DictReader(open(os.path.join(RES, "footprint.csv"))))
m33 = [r for r in fp if "M33" in r["target"]][0]


def info():
    infographic(os.path.join(FIG, "infographic.png"), kicker="tinyml-edge-lab  |  edge AI",
        title="How few bits can a vibration classifier use before a $2 chip stops trusting it?",
        story="Imagine squeezing a photograph into fewer and fewer colours. At first nobody notices; then faces turn to blobs. A neural network behaves the same way when its weights are rounded to 4, 3 and then 2 bits. "
              "This lab rounds the same tiny fault classifier two ways, after training and during training, then adds sensor noise to see what breaks.",
        steps=[("Train a small model", "A 12-input network learns to tell four machine-vibration states apart from synthetic sensor windows."),
               ("Shrink the numbers", "Weights are rounded to 8, 6, 4, 3 and 2 bits, either after training (PTQ) or while training (QAT)."),
               ("Run it with integers only", "The model becomes integer-only C. It is checked bit-for-bit against a reference and measured for size.")],
        stats=[(f"{m('clean','QAT',2):.0f}%", f"2-bit accuracy with quantisation-aware training; rounding after training gives {m('clean','PTQ',2):.0f}%"),
               (f"{m(NOISE,'float',32):.0f}%", f"float model accuracy when sensor noise doubles; trained with noise it keeps {m(NOISE,'float+noise-aug',32):.0f}%"),
               (f"{m33['text_plus_rodata_bytes']} B", f"flash for the whole integer-only classifier on a Cortex-M33 ({m33['macs_per_inference']} multiply-adds per decision)")],
        caveat="Synthetic vibration data, one small network, no real machine recordings. Footprint is measured by cross-compiling the C code, not by running on a board, and says nothing about energy. "
               "The larger risk in practice is distribution shift, which the noise test only hints at.", accent="violet", repo="github.com/olamida/tinyml-edge-lab")


def anim():
    bits = [8, 6, 4, 3, 2]; meths = [("PTQ", "PTQ\n(round after)", ACC["coral"]), ("QAT", "QAT\n(round during)", ACC["teal"]), ("QAT+noise-aug", "QAT +\nnoise aug.", ACC["indigo"])]
    fig, _, _ = stage(10.4, 5.6, "Fewer bits, same classifier", "Animated from results/accuracy.csv: mean test accuracy over seeds")
    axs = [fig.add_axes([0.07, 0.2, 0.40, 0.58]), fig.add_axes([0.57, 0.2, 0.40, 0.58])]
    tests = [("clean", "clean sensor data"), (NOISE, "sensor noise doubled")]
    bars = []
    for ax, (tk, tl) in zip(axs, tests):
        ax.set_ylim(0, 105); ax.set_xlim(-0.6, 3.6); ax.set_title(tl, fontsize=11, loc="left"); ax.set_xticks(range(3)); ax.set_xticklabels([x[1] for x in meths], fontsize=8.5)
        ax.axhline(m(tk, "float", 32), color=MUTED, ls="--", lw=1); ax.text(2.5, m(tk, "float", 32) + 1.5, f"float {m(tk,'float',32):.0f}%", ha="left", fontsize=8.5, color=MUTED)
        ax.axhline(25, color="#cbbfae", lw=0.8); ax.text(2.5, 23.5, "chance 25%", fontsize=8, color=MUTED, va="top")
        bars.append(ax.bar(range(3), [0, 0, 0], color=[c for _, _, c in meths], width=0.62))
    labs = [[ax.text(i, 0, "", ha="center", fontsize=10, fontweight="bold") for i in range(3)] for ax in axs]
    badge = fig.text(0.965, 0.915, "", ha="right", fontsize=18, fontweight="bold", color=INK)
    ct = caption(fig, "")
    per = 16; ease = lambda u: u * u * (3 - 2 * u)
    val = lambda tk, b: [m(tk, mm, b) if (tk, mm, b) in acc else np.nan for mm, _, _ in meths]
    def upd(i):
        s = min(i // per, len(bits) - 1); u = ease(min((i % per) / (per * 0.6), 1.0)); b = bits[s]
        badge.set_text(f"{b}-bit weights")
        for a, (tk, _) in enumerate(tests):
            tgt = np.nan_to_num(val(tk, b), nan=0.0)
            prev = np.nan_to_num(val(tk, bits[s - 1]), nan=0.0) if s > 0 else np.zeros(3)
            cur = prev + (tgt - prev) * u
            for j, bar in enumerate(bars[a]):
                bar.set_height(cur[j]); labs[a][j].set_position((j, cur[j] + 1.5)); labs[a][j].set_text(f"{cur[j]:.0f}%" if tgt[j] > 0 else "n/a")
        ct.set_text({8: "Eight bits: rounding is invisible.", 6: "Six bits: still fine.", 4: "Four bits: the first cracks appear under noise.",
                     3: "Three bits: training with the rounding in the loop starts to pay off.", 2: "Two bits: rounding afterwards collapses; training for it survives."}[b])
    print("gif", render_gif(fig, upd, per * len(bits), os.path.join(FIG, "anim_bits.gif"), fps=14, colors=64, hold_last=14))
if __name__ == "__main__": info(); anim()
