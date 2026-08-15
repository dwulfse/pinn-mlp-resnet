"""Implementation of fully-connected MLP for solving Burgers' equation"""

import os

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import random

import common

## Network architecture
## For comparison between single layer network, and a reference
## network of 6 hidden layers with 8 neurons each
ref_arch = [2] + [8] * 6 + [1]
SL_neurons = [1, 2, 4, 8, 16, 32, 64, 128, 256]

SL_architectures = {
    "single-layer1": [2, 1, 1],
    "single-layer2": [2, 2, 1],
    "single-layer4": [2, 4, 1],
    "single-layer8": [2, 8, 1],
    "single-layer16": [2, 16, 1],
    "single-layer32": [2, 32, 1],
    "single-layer64": [2, 64, 1],
    "single-layer128": [2, 128, 1],
    "single-layer256": [2, 256, 1],
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")


## Initialise random parameters for fully-connected MLP
def init_mlp(layers, key):
    """Set up parameters for a fully-connected MLP."""
    params = []
    # generate random keys for each layer
    keys = random.split(key, len(layers) - 1)

    for in_size, out_size, k in zip(layers[:-1], layers[1:], keys):
        w_key, _ = random.split(k)
        # initialise weights as random normal distribution scaled by
        # sqrt(2/(n_in+ n_out))
        # shape (n_in, n_out) for each layer
        w = random.normal(w_key, (in_size, out_size)) * jnp.sqrt(2 / (in_size + out_size))
        # initialise biases as zeros
        # shape (n_out, ) for each layer
        b = jnp.zeros((out_size,))
        params.append((w, b))

    return params


## Forward pass of MLP
def mlp(params, x):
    """Forward pass of the MLP for each neuron (or array of neurons)."""
    for w, b in params[:-1]:
        # compute Wx + b and apply tanh activation function
        x = jnp.tanh(jnp.dot(x, w) + b)

    # compute Wx + b for output layer (no activation function)
    w, b = params[-1]

    return jnp.dot(x, w) + b


def train(pr_key, arch, n_iters=10000, lr=1e-3, nf=10000, ni=200, nb=200):
    """Initialise and train an MLP with the given architecture."""
    pr_key, subkey = random.split(pr_key)
    params = init_mlp(arch, subkey)  # initialise MLP parameters

    loss_func = common.make_loss_func(mlp)

    return common.run_training_loop(params, loss_func, pr_key, n_iters, lr, nf, ni, nb)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ## Set random seed for reproducibility
    PR_key = random.key(0)

    ## Parameters for training
    N_ITERS = 10000  # number of iterations
    LR = 1e-3  # learning rate
    NF = 10000  # number of collocation points
    NI = 200  # number of initial condition points
    NB = 200  # number of boundary condition points

    ## Train reference model
    print("Training reference model")
    parameters, losses = train(PR_key, ref_arch, N_ITERS, LR, NF, NI, NB)

    # evaluate trained model and store results
    x, t, u = common.evaluate_solution(mlp, parameters)
    ref_result = {"loss": losses, "x": x, "t": t, "u": u}

    ## Train models for each architecture
    # setup results dictionary
    results = {}
    errors = []
    for name, arch in SL_architectures.items():
        print(f"Training {name} model")
        parameters, losses = train(PR_key, arch, N_ITERS, LR, NF, NI, NB)
        # evaluate trained model and store results
        x, t, u = common.evaluate_solution(mlp, parameters)
        results[name] = {"loss": losses, "x": x, "t": t, "u": u}

        # calculate grid norm error
        errors.append(jnp.sqrt(jnp.mean((u - ref_result["u"]) ** 2)))

    ## Plot loss convergence for each architecture
    plt.figure()
    plt.semilogy(ref_result["loss"], label="reference")
    for name, res in results.items():
        plt.semilogy(res["loss"], label=name)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("MLP Loss Convergence")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "mlp_loss_convergence.png"))
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    xx, tt = jnp.meshgrid(ref_result["x"], ref_result["t"])
    ax.plot_surface(xx, tt, ref_result["u"], cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("u(x, t)")
    ax.set_title("Reference Solution Surface")
    plt.savefig(os.path.join(OUTPUT_DIR, "mlp_reference_surface.png"))
    plt.show()
    ## Plot solution surface for each architecture
    for name, res in results.items():
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        xx, tt = jnp.meshgrid(res["x"], res["t"])
        ax.plot_surface(xx, tt, res["u"], cmap="viridis")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_zlabel("u(x, t)")
        ax.set_title(f"{name} Solution Surface")
        plt.savefig(os.path.join(OUTPUT_DIR, f"mlp_{name}_surface.png"))
        plt.show()

    plt.figure()
    for t in jnp.linspace(0, 1, 6):
        idx = int(t * (len(ref_result["t"]) - 1))
        plt.plot(ref_result["x"], ref_result["u"][idx, :], label=f"t={t:.1f}")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.title("Reference Solution Slices at Different Times")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "mlp_reference_slices.png"))
    plt.show()
    ## Plot solution slices at 0.3 time intervals
    for name, res in results.items():
        plt.figure()
        for t in jnp.linspace(0, 1, 6):
            idx = int(t * (len(res["t"]) - 1))
            plt.plot(res["x"], res["u"][idx, :], label=f"t={t:.1f}")
        plt.xlabel("x")
        plt.ylabel("u(x, t)")
        plt.title(f"{name} Solution Slices at Different Times")
        plt.legend()
        plt.grid()
        plt.savefig(os.path.join(OUTPUT_DIR, f"mlp_{name}_slices.png"))
        plt.show()

    ## Plot error convergence for each single layer architecture
    plt.figure()
    plt.loglog(SL_neurons, errors, marker="o")
    plt.xlabel("Number of Neurons")
    plt.ylabel("Error against reference")
    plt.title("Grid Norm Error Convergence")
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "mlp_error_convergence.png"))
    plt.show()
