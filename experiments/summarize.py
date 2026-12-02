import csv, collections, math, os, statistics as st
R = os.path.join(os.path.dirname(__file__), "..", "results")
d = collections.defaultdict(list)
for r in csv.DictReader(open(f"{R}/accuracy.csv")): d[(r["method"], int(r["bits"]), r["test"])].append(float(r["acc"]))
out = ["| method | weight bits | accuracy, clean test | accuracy, noise x2 test |", "|---|---|---|---|"]
for (m, b) in sorted({(k[0], k[1]) for k in d}, key=lambda t: (t[0] != "float", t[0], -t[1])):
    cells = []
    for t in ("clean", "shifted(noise x2)"):
        v = d[(m, b, t)]; cells.append(f"{100*st.mean(v):.1f} ± {100*1.96*st.stdev(v)/math.sqrt(len(v)):.1f} %")
    out.append(f"| {m} | {b} | {cells[0]} | {cells[1]} |")
open(f"{R}/summary.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
