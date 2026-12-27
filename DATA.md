# The simulations

`data/index.jsonl` has one line for each of 10,002 simulations: the SHA-256 of its three files, the filter type, the solver time in seconds (`wallS`) and its use (`split`). The archives hold, for each one, `spec.json` (board, substrate, ports, band, solver settings), `layout.json` (metal rectangles in mm on a 0.15 mm grid) and `sparams.json` (complex S11 and S21).

All are planar microstrip filters over a metal ground: stepped-impedance lowpass and edge-coupled bandpass. All come from [openEMS](https://github.com/thliebig/openEMS) 0.37, a solver that steps the fields through time on a grid.

| `split` | Count | What it is |
|---|---:|---|
| `train` | 9,969 | Coarse mesh, 101 frequencies, 1,250 or 2,050 time steps. Never used to decide whether a filter meets its limits. |
| `dev`, `dev-screen` | 13 | Full mesh, 801 frequencies. Four of the screens repeat a layout with an early stop; the fit uses the longer run. |
| `cal` | 8 | Full mesh, for calibration. |
| `val` | 10 | Full mesh, held out. Never used in a fit. |
| `adversarial` | 2 | Full mesh, made after the weights were final, to mislead the surrogate. |

The first four rows make 10,000 simulations. The fit uses 9,969 coarse and 17 full ones. The model sizes in `results/by_size.json` are compared on the same ten held-out layouts, so those errors are not a fresh test.

The two misleading layouts, `cut2` and `cut4`, come from one lowpass filter that meets its limits. One narrow link was moved sideways by 27 grid cells, so that it no longer touches its neighbours and the line is interrupted.

## Making them again

The specs, layouts and solver calls use the RF code of [Hardware Bench](https://github.com/tangle-network/hardware-bench). Commit `842e52b` works.

```sh
git clone https://github.com/tangle-network/hardware-bench
PYTHONPATH=hardware-bench python3 generate/coarse.py --check
```

This draws all coarse filters again and compares them with the index; it needs NumPy and SciPy. The simulations themselves need openEMS and its Python bindings. `mesh` in `generate/coarse.py` is the coarse grid. `generate/engine.py` and `generate/panel.py` ran the full-mesh cases.
