"""20 seeds: float vs post-training int-N vs quantisation-aware int-N, on clean and noise-shifted test data."""
import csv, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from tinyml.data import dataset
from tinyml.mlp import forward, predict_int, quantise_model, standardise_fit, train
from tinyml.codegen import build_host
ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = os.path.join(ROOT, "results"); os.makedirs(OUT, exist_ok=True)
SEEDS = 4 if "--quick" in sys.argv else 20
rows = []
for seed in range(SEEDS):
    Xtr, ytr = dataset(300, 100 + seed)
    mu, sd = standardise_fit(Xtr); Xtr = (Xtr - mu) / sd
    tests = {"clean": dataset(150, 200 + seed, 1.0), "shifted(noise x2)": dataset(150, 300 + seed, 2.0)}
    tests = {k: ((X - mu) / sd, y) for k, (X, y) in tests.items()}
    base = train(Xtr, ytr, seed, epochs=100)
    for k, (X, y) in tests.items():
        rows.append(dict(seed=seed, test=k, method="float", bits=32, acc=(forward(base, X).argmax(1) == y).mean()))
    for bits in (8, 6, 4, 3, 2):
        m = quantise_model(base, Xtr, bits)
        for k, (X, y) in tests.items():
            rows.append(dict(seed=seed, test=k, method="PTQ", bits=bits, acc=(predict_int(m, X) == y).mean()))
    for bits in (4, 3, 2):
        qat = train(Xtr, ytr, seed, epochs=40, lr=0.003, wq=bits, init_params=[(W.copy(), b.copy()) for W, b in base])
        m = quantise_model(qat, Xtr, bits)
        for k, (X, y) in tests.items():
            rows.append(dict(seed=seed, test=k, method="QAT", bits=bits, acc=(predict_int(m, X) == y).mean()))
    # noise-augmented training (half the windows at noise x2), tested on the same two sets
    Xa1, ya1 = dataset(150, 400 + seed, 1.0); Xa2, ya2 = dataset(150, 500 + seed, 2.0)
    Xa, ya = np.concatenate([Xa1, Xa2]), np.concatenate([ya1, ya2])
    mua, sda = standardise_fit(Xa); Xa = (Xa - mua) / sda
    tests_a = {k: (dataset(150, 200 + seed, 1.0) if k == "clean" else dataset(150, 300 + seed, 2.0)) for k in tests}
    tests_a = {k: ((X - mua) / sda, y) for k, (X, y) in tests_a.items()}
    fa = train(Xa, ya, seed, epochs=100)
    for k, (X, y) in tests_a.items():
        rows.append(dict(seed=seed, test=k, method="float+noise-aug", bits=32, acc=(forward(fa, X).argmax(1) == y).mean()))
    qa3 = train(Xa, ya, seed, epochs=40, lr=0.003, wq=3, init_params=[(W.copy(), b.copy()) for W, b in fa])
    m = quantise_model(qa3, Xa, 3)
    for k, (X, y) in tests_a.items():
        rows.append(dict(seed=seed, test=k, method="QAT+noise-aug", bits=3, acc=(predict_int(m, X) == y).mean()))
    print("seed", seed, flush=True)
with open(f"{OUT}/accuracy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# footprint of the seed-0 8-bit model (compile only)
Xtr, ytr = dataset(300, 100); mu, sd = standardise_fit(Xtr); Xtr = (Xtr - mu) / sd
m8 = quantise_model(train(Xtr, ytr, 0, epochs=100), Xtr, 8)
_, d = build_host(m8)
n_w = sum(l["W"].size for l in m8["layers"]); n_b = sum(l["b"].size for l in m8["layers"])
macs = n_w
fp = []
T = {"Cortex-M33": ["--target=thumbv8m.main-none-eabi", "-mcpu=cortex-m33"], "Cortex-M0+": ["--target=thumbv6m-none-eabi", "-mcpu=cortex-m0plus"],
     "ATmega328P (AVR)": ["--target=avr", "-mmcu=atmega328p"]}
for name, flags in T.items():
    o = os.path.join(tempfile.mkdtemp(), "m.o")
    r = subprocess.run(["clang", *flags, "-Os", "-ffreestanding", "-I", d, "-c", os.path.join(ROOT, "c", "mlp.c"), "-o", o], capture_output=True, text=True)
    if r.returncode:
        print("skip", name, r.stderr[:200]); continue
    size = subprocess.run(["llvm-size", o], capture_output=True, text=True).stdout.strip().splitlines()[-1].split()
    rel = subprocess.run(["llvm-objdump", "-r", o], capture_output=True, text=True).stdout
    h = sorted(set(re.findall(r"R_\w+\s+(__\w+)", rel)))
    fp.append(dict(target=name, text_plus_rodata_bytes=int(size[0]), bss_bytes=int(size[2]), helper_symbols=" ".join(h), params=n_w + n_b, macs_per_inference=macs,
                   weights_flash_bytes_int8=n_w, weights_flash_bytes_packed_4bit=(n_w * 4 + 7) // 8, weights_flash_bytes_packed_2bit=(n_w * 2 + 7) // 8))
with open(f"{OUT}/footprint.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(fp[0])); w.writeheader(); w.writerows(fp)
for r in fp: print(r)
