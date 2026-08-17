# Physics-Informed Neural Networks for Burgers' Equation

A comparison of two neural network architectures — a Multi-Layer Perceptron
(MLP) and a Residual Network (ResNet) — trained as Physics-Informed Neural
Networks (PINNs) to solve a modified viscous Burgers' equation, implemented
in [JAX](https://github.com/jax-ml/jax).

PINNs solve a PDE without training data: instead of fitting to solution
samples, the network is trained to minimize how badly it violates the PDE,
its initial condition, and its boundary conditions at randomly sampled
points in the domain.

## The problem

```
u_t + a·u·u_x - ν·u_xx - r·u² = 0,   x ∈ [-1, 1],  t ∈ [0, 1]
```

with initial condition `u(x, 0) = -sin(πx)`, boundary conditions
`u(-1, t) = u(1, t) = 0`, and parameters `a = 1`, `ν = 0.005`, `r = 0.5`.

## Approach

**MLP (`src/mlp.py`)** — single-layer perceptrons with widths from 1 to 256
neurons are trained and compared against a 6-layer, 8-neuron reference
network. Grid-norm error against the reference decreases as network width
increases, consistent with the Universal Approximation Theorem.

**ResNet (`src/resnet.py`)** — a residual network with 3 residual blocks of
8 neurons each, using the original residual formulation from
[He et al. 2015](https://arxiv.org/abs/1512.03385) (chosen over the
[2016 pre-activation variant](https://arxiv.org/abs/1603.05027) because it
gave lower loss at this depth). The ResNet reaches a marginally lower loss
than the MLP reference in the same iteration budget, and is notably more
stable across repeated runs — the MLP's loss varies by almost a full order
of magnitude between repeats, while the ResNet's stays consistent.

Both networks use Glorot-scaled initialization
([Glorot & Bengio, 2010](https://proceedings.mlr.press/v9/glorot10a.html)),
`tanh` activations, and are trained with Adam via
[optax](https://github.com/google-deepmind/optax) for 10,000 iterations.

The full write-up, with detailed methodology, all figures, and derivations,
is in [`report/CAM_CW_2.pdf`](report/CAM_CW_2.pdf).

## Results

| | |
|---|---|
| ![MLP loss convergence across architectures](figures/MLP-conv-single-comp-2.png) | ![Grid norm error vs. neuron count](figures/MLP-error-2.png) |
| ![ResNet loss convergence](figures/ResNet-conv.png) | ![ResNet solution surface](figures/ResNet-surf.png) |
| ![single-layer64 vs. reference solution surfaces](figures/surface-comp.png) | ![MLP reference solution surface](figures/MLP-ref-sol.png) |

More figures — including per-architecture convergence and solution plots,
and repeat-run stability comparisons — are in [`figures/`](figures/).

## Repo structure

```
.
├── src/
│   ├── common.py      # shared sampling, PDE residual, loss, and training loop
│   ├── mlp.py          # MLP architecture + experiment driver
│   └── resnet.py       # ResNet architecture + experiment driver
├── results/
│   └── mlp_loss_log.csv
├── figures/             # result plots referenced in the report
├── report/
│   └── CAM_CW_2.pdf     # full write-up
├── requirements.txt
└── ruff.toml
```

## Running it

```
pip install -r requirements.txt
python src/mlp.py
python src/resnet.py
```

Each script trains its model(s), prints loss every 500 iterations, and saves
plots to `output/` (created automatically) as well as displaying them.

## Background

This started as coursework for MATH4064 (Computational & Applied
Mathematics) at the University of Nottingham, and has since been cleaned up
for presentation — the model architectures, hyperparameters, and results are
unchanged from the original submission.

## License

Released under the [MIT License](LICENSE).
