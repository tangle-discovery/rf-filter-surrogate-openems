# A fast surrogate for microstrip filters that missed its target

The surrogate missed its accuracy target by a wide margin. It predicts the S-parameters of a microstrip filter in about 3 ms, where the openEMS field solver took 90 to 424 s on the same layouts. On ten held-out filters the median worst error over the band was 16.7 dB; the target was 1 dB. More simulations did not help: the error was 16.5 dB with 1,000 and 16.7 dB with 10,000. It also passed two filters whose line is cut, where the solver finds about 53 dB of loss and 0.9 dB is allowed. Do not use it without a solver check. Ten is a small sample.

A plain average of the calibration spectra has a larger worst error (24.1 dB) and a slightly smaller typical one (1.04 against 1.16 dB, median over frequencies).

## How to check it

You need `gcc`, json-c with its headers, Python 3.10 or later and NumPy.

```sh
gcc -std=gnu11 -O3 -o surrogate/predict surrogate/predict.c -ljson-c -lm
python3 unpack.py                        # 5 s, writes 240 MB
python3 check.py                         # 5 s
OPENBLAS_NUM_THREADS=1 python3 fit.py    # 4-12 s, writes refit/
```

Our refit gave the same errors to within 0.00001 dB. Its weight file differs in the last digits.

## What is not shown

- We did not run openEMS again. We took the archived spectra as they are.
- The solver times come from another computer.
- The cause is open. In a separate test, a similar fit missed held-out coarse simulations by 12 dB too, so the mesh is not the only problem.
- Other filter types were not tried, and phase is not predicted.

## Files

- `surrogate/`: C program and weights.
- `data/`: 10,002 simulations, described in `DATA.md`.
- `results/`: errors by number of simulations and by model size, and the two false passes.
- `unpack.py`, `check.py`, `fit.py`: the check.
- `generate/`: how the filters were drawn and simulated.

## Sources

- [openEMS](https://github.com/thliebig/openEMS), the field solver.
- [Hardware Bench](https://github.com/tangle-network/hardware-bench), the filter generator and solver set-up.

Made by AI agents on [Disco](https://disco.tangle.tools).
