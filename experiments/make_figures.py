import csv, collections, math, os, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(__file__); d = collections.defaultdict(list)
for r in csv.DictReader(open(f"{H}/../results/accuracy.csv")): d[(r["method"], int(r["bits"]), r["test"])].append(float(r["acc"]))
def ms(k): v = d[k]; return 100 * st.mean(v), 100 * 1.96 * st.stdev(v) / math.sqrt(len(v))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
bits = [8, 6, 4, 3, 2]
for m, c, mk in (("PTQ", "#c0392b", "o-"), ("QAT", "#1b7f5c", "s-")):
    bs = [b for b in bits if (m, b, "clean") in d]
    mm = [ms((m, b, "clean")) for b in bs]
    ax[0].errorbar(bs, [x[0] for x in mm], yerr=[x[1] for x in mm], fmt=mk, color=c, capsize=3, label={"PTQ": "post-training", "QAT": "quantisation-aware"}[m])
ax[0].axhline(ms(("float", 32, "clean"))[0], color="k", ls=":", label="float"); ax[0].invert_xaxis(); ax[0].set_xlabel("weight bits"); ax[0].set_ylabel("accuracy, clean test (%)")
ax[0].set_title("Quantisation: where does accuracy break?"); ax[0].legend(fontsize=8)
labs = [("float", 32, "float"), ("PTQ", 8, "int8 PTQ"), ("QAT", 3, "3-bit QAT"), ("float+noise-aug", 32, "float, noise-aug"), ("QAT+noise-aug", 3, "3-bit QAT, noise-aug")]
for i, (m, b, l) in enumerate(labs):
    for j, (t, col) in enumerate((("clean", "#2a6f97"), ("shifted(noise x2)", "#e67e73"))):
        mu, e = ms((m, b, t)); ax[1].bar(i + (j - .5) * .38, mu, .38, yerr=e, color=col, capsize=3, label=t if i == 0 else None)
ax[1].axhline(25, color="gray", ls=":", label="chance (25%)")
ax[1].set_xticks(range(len(labs))); ax[1].set_xticklabels([l[2] for l in labs], rotation=15, fontsize=8); ax[1].set_ylabel("accuracy (%)")
ax[1].set_title("Noise shift is the real risk, not bit width"); ax[1].set_ylim(0, 118); ax[1].legend(fontsize=8, ncol=3, loc="upper center")
plt.tight_layout(); os.makedirs(f"{H}/../figures", exist_ok=True); plt.savefig(f"{H}/../figures/fig_tinyml.png", dpi=160)
