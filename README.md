# tinyml-edge-lab

![ci](https://github.com/olamida/tinyml-edge-lab/actions/workflows/ci.yml/badge.svg)

**Question:** how small can a neural-network fault classifier get on a microcontroller, and does shrinking it
(int8, 4-, 3-, 2-bit weights) matter more or less than other deployment risks? Synthetic machine-vibration data
(healthy / imbalance / looseness / bearing defect: motor, pump and transformer-style condition monitoring).
NumPy only for training; **integer-only C inference** that is bit-exact with a Python reference; footprint measured by
cross-compilation. No hardware.

![results](figures/fig_tinyml.png)

## At a glance

![Infographic summarising the tinyml-edge-lab results](figures/infographic.png)

![Animation: Animated from results/accuracy.csv: accuracy as weight bits shrink.](figures/anim_bits.gif)

*Animated from results/accuracy.csv: accuracy as weight bits shrink. Regenerate with `python experiments/make_media.py`.*

## Research context

**Problem.** Condition monitoring of motors, pumps and transformers is a natural use for on-device inference on cheap microcontrollers, where there is no cloud link, little power and little memory. A model must be tiny and integer-only, and still keep working when conditions drift. **Decision it informs:** which weight bit width and training recipe to deploy, and which validation (distribution shift) to do *before* optimising bits.

**Published methods this repository implements or compares.**
* **Affine integer quantisation with int32 accumulation and multiplier-plus-shift requantisation** (Jacob et al. 2018): the scheme implemented in the C inference code.
* **Post-training quantisation versus quantisation-aware training** (Krishnamoorthi 2018) using the **straight-through estimator** (Bengio et al. 2013).
* **Noise augmentation** as a distribution-shift remedy; footprint and helper-call counting by cross-compilation.

**Industry tools this maps to (next steps, not used here).** TensorFlow Lite Micro / LiteRT (David et al. 2021), CMSIS-NN, Edge Impulse, vendor accelerators (for example the Silicon Labs MVP on EFR32MG24) and ExecuTorch. They are deployment runtimes for models like this one; none is used here. Real vibration data (for example the Case Western Reserve University bearing data set) is the next validation step.

**Open research questions.**
* Do the bit-width and noise-shift conclusions hold on a real vibration data set?
* Can a 32-bit-only requantisation avoid the 64-bit helper calls on Cortex-M0+ with no accuracy loss?
* What are the measured cycles and energy per inference once the feature extraction is also integer-only?


## Pipeline
`data.py` (256-sample windows at 2 kHz, 12 features: RMS, kurtosis, crest factor, mean |dx|, 8 log band energies) ->
`mlp.py` (12-16-8-4 MLP, Adam, post-training quantisation, quantisation-aware training with a straight-through estimator, integer reference
inference with TFLite-style int32 multiplier + shift requantisation) -> `codegen.py` (emits `model.h` for `c/mlp.c`).

## Results (20 seeds, mean ± 95% CI; `results/summary.md`, `results/footprint.csv`)
| method | weight bits | clean test | noise x2 test |
|---|---|---|---|
| float | 32 | 99.0 ± 0.2 % | 32.7 ± 3.6 % |
| post-training int | 8 / 4 | 99.1 / 98.9 % | 32.7 / 33.4 % |
| post-training int | 3 | 96.8 ± 1.0 % | 34.8 % |
| post-training int | 2 | **51.2 ± 7.2 %** | 30.6 % |
| quantisation-aware | 3 | 99.0 ± 0.2 % | 33.5 % |
| quantisation-aware | 2 | **95.1 ± 3.3 %** | 37.6 % |
| float, noise-augmented training | 32 | 98.5 ± 0.2 % | **96.0 ± 0.4 %** |
| 3-bit QAT, noise-augmented | 3 | 97.7 ± 0.5 % | **95.1 ± 0.5 %** |

1. **int8 and even 4-bit post-training quantisation are free** on this task (within the intervals); 3-bit loses ~2 points; **2-bit post-training collapses to 51%**, but **quantisation-aware training recovers it to 95%**.
2. **The real risk was distribution shift, not bit width.** Doubling the sensor noise at test time drops *every* model, float included, to ~33% (chance is 25%). Training with noise-augmented data restores 96% (float) and 95% (3-bit QAT). Lesson: validate under realistic shift before optimising bits.
3. **Footprint, compile-only (`-Os`, generated model for seed 0, 380 parameters, 352 MACs/inference):** 936 B code+weights on Cortex-M33 with **no library calls**; 872 B on Cortex-M0+ but with **three 64-bit helper calls** (`__aeabi_lmul/lasr/llsl`) from the 64-bit requantisation; 1412 B on AVR with `__muldi3`. Byte counts depend on the clang version. Packing weights would need 176 B (4-bit) or 88 B (2-bit) instead of 352 B (int8); the C here stores one weight per byte, so the packed numbers are computed, not measured.
4. C inference equals the Python integer reference **exactly** on 150 random samples at 8 and 4 bits plus saturated extreme inputs (tests).

## Limitations
* Synthetic signals from my own generator; real machines are messier. The task is easy (99% float accuracy), so differences between methods only show at very low bit width.
* Per-tensor symmetric quantisation only; no per-channel, no activation bit-width study (activations stay int8).
* The 64-bit requantisation multiply is the part that hurts small cores; a 32-bit-only variant is a natural next step. No cycle or energy measurements.
* Features are computed in floating point on the host; an MCU port would need an integer FFT/feature path.

## Reproduce
```bash
pip install numpy matplotlib pytest      # gcc for the host build; clang for the optional footprint step
PYTHONPATH=src python -m pytest -q tests          # 8 passed
python experiments/run_experiments.py && python experiments/summarize.py && python experiments/make_figures.py
```
MIT licensed.

## References

1. Jacob, B. et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR 2018*. arXiv:1712.05877
2. Krishnamoorthi, R. (2018). Quantizing deep convolutional networks for efficient inference: a whitepaper. arXiv:1806.08342
3. Bengio, Y., Leonard, N. and Courville, A. (2013). Estimating or propagating gradients through stochastic neurons for conditional computation. arXiv:1308.3432 (the straight-through estimator).
4. David, R. et al. (2021). TensorFlow Lite Micro: embedded machine learning for TinyML systems. *MLSys 2021*. arXiv:2010.08678
