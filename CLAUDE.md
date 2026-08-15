# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Originally a coursework submission for MATH4064 (Computational & Applied Mathematics) Coursework 2 at the University of Nottingham (submitted May 2025), now cleaned up as a portfolio piece. It implements Physics-Informed Neural Networks (PINNs) to solve a modified Burgers' equation `u_t + a*u*u_x - ν*u_xx - r*u² = 0`, comparing an MLP (`src/mlp.py`) and a ResNet (`src/resnet.py`) architecture. `report/CAM_CW_2.pdf` is the full write-up. Model architecture, hyperparameters, and results must not change — treat further work as presentation/tidying unless told otherwise.

## Stack

Pure Python 3.12, JAX-based (`jax`, `jaxlib`, `optax`, `chex`, `numpy`, `scipy`, `matplotlib`), pinned in `requirements.txt`. `jaxlib==0.6.0` has no wheels for interpreters newer than 3.12/3.13, so an old-enough Python is required to install as pinned.

## Structure

- `src/common.py` — shared sampling, PDE-residual, loss, and training-loop code used by both models.
- `src/mlp.py` — MLP architecture, training driver, and plotting; run with `python src/mlp.py`.
- `src/resnet.py` — ResNet architecture, training driver, and plotting; run with `python src/resnet.py`.
- `results/mlp_loss_log.csv` — logged MLP loss values.
- `figures/` — result plots referenced in the report (includes `-rep2`/`-rep3` suffixed images, which are legitimate repeat-run stability figures from the report's Appendix A, not scratch duplicates).
- `report/CAM_CW_2.pdf` — the full write-up.

## Gotchas

- Both scripts are standalone, GUI-dependent, and call `plt.show()` — but now also `plt.savefig()` into `output/` (gitignored) first, so they can run headlessly (e.g. with `MPLBACKEND=Agg`).
- Each trains 9 MLP architectures plus a reference model, or the ResNet, for 10,000 iterations — full re-runs are long.
- Training uses a fixed JAX PRNG seed (`random.key(0)`) for reproducibility. `src/mlp.py` and `src/resnet.py` were refactored out of the original monolithic scripts; the refactor was verified to produce bit-identical losses/params against the pre-refactor originals (checked with a reduced-iteration run under a fresh Linux JAX install — the shipped `.venv` in this repo is Windows-only and won't run here).
- No test suite. `ruff` is configured (`ruff.toml`) for linting — run with `ruff check src/`. It currently passes clean.
