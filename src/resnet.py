"""ResNet for Burgers' equation"""

import os

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import random

import common

## ResNet architecture
N_BLOCK = 3
BLOCK_SIZE = 8
N_IN = 2
N_OUT = 1

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")


## ResNet initialisation
def init_resnet(n_blocks, block_size, n_in, n_out, key):
    """Initialise parameters for ResNet with n_block residual blocks,
    each with two layers of block size neurons.
    """
    params = {"blocks": []}
    # generate random keys for each layer
    keys = random.split(key, 3 * n_blocks + 1)
    in_size = n_in

    idx = 0
    for i in range(n_blocks):
        k1, k2, k_skip = keys[idx], keys[idx + 1], keys[idx + 2]
        idx += 3
        # first layer in block is in_size x block_size
        w1 = random.normal(k1, (in_size, block_size)) * jnp.sqrt(2 / (in_size + block_size))
        b1 = jnp.zeros((block_size,))
        # second layer in block is block_size x block_size
        w2 = random.normal(k2, (block_size, block_size)) * jnp.sqrt(2 / (block_size + block_size))
        b2 = jnp.zeros((block_size,))
        # skip projection to match input and output sizes
        # (identity if in_size == block_size)
        if in_size != block_size:
            w_skip = random.normal(k_skip, (in_size, block_size)) * jnp.sqrt(
                2 / (in_size + block_size)
            )
            b_skip = jnp.zeros((block_size,))
        else:
            w_skip = jnp.eye(block_size)
            b_skip = jnp.zeros((block_size,))
        params["blocks"].append((w1, b1, w2, b2, w_skip, b_skip))
        in_size = block_size

    # final layer in block is block_size x n_out
    w_out = random.normal(keys[-1], (block_size, n_out)) * jnp.sqrt(2 / (block_size + n_out))
    b_out = jnp.zeros((n_out,))
    params["head"] = (w_out, b_out)

    return params


## Forward pass of ResNet
def resnet(params, x):
    """Forward pass of the each residual block (F(r) + r), then output layer."""
    r = x
    for w1, b1, w2, b2, w_skip, b_skip in params["blocks"]:
        # compute tanh(W1 tanh(W2 (r) + b1) + b2) + r residual block value
        y = jnp.tanh(jnp.dot(r, w1) + b1)
        y = jnp.dot(y, w2) + b2
        # apply skip projection
        s = jnp.dot(r, w_skip) + b_skip
        r = jnp.tanh(s + y)

    # compute W r + b for output layer (no activation function/ residual)
    w_out, b_out = params["head"]

    return jnp.dot(r, w_out) + b_out


def train(key, n_block, block_size, n_in, n_out, n_iters=10000, lr=1e-3, nf=10000, ni=200, nb=200):
    """Initialise and train a ResNet with the given architecture."""
    params = init_resnet(n_block, block_size, n_in, n_out, key)

    loss_func = common.make_loss_func(resnet)

    return common.run_training_loop(params, loss_func, key, n_iters, lr, nf, ni, nb)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ## Set random seed for reproducibility
    key = random.key(0)

    ## Train ResNet model
    print("Training...")
    parameters, losses = train(key, N_BLOCK, BLOCK_SIZE, N_IN, N_OUT)

    # evaluate trained model and store results
    x, t, u = common.evaluate_solution(resnet, parameters)

    ## Plot loss convergence for each architecture
    plt.figure()
    plt.semilogy(losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("ResNet Loss Convergence")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "resnet_loss_convergence.png"))
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    xx, tt = jnp.meshgrid(x, t)
    ax.plot_surface(xx, tt, u, cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("u(x, t)")
    ax.set_title("ResNet Solution Surface")
    plt.savefig(os.path.join(OUTPUT_DIR, "resnet_surface.png"))
    plt.show()

    plt.figure()
    for ti in jnp.linspace(0, 1, 6):
        idx = int(ti * (len(t) - 1))
        plt.plot(x, u[idx, :], label=f"t={ti:.1f}")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.title("ResNet Solution Slices at Different Times")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "resnet_slices.png"))
    plt.show()
