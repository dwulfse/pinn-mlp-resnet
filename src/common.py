"""Shared sampling, PDE-residual, loss, and training-loop code for the
MLP and ResNet PINNs.
"""

import jax
import jax.numpy as jnp
import optax
from jax import grad, random, vmap

## Problem parameters
## PROBLEM: u_t + a u u_x - nu u_xx - r u^2 = 0
A = 1.0
NU = 0.005
R = 0.5


## Sampling data
def sample_colloc(key, N):
    """Generate random collocation points (x, t) for the PDE."""
    # random uniform distribution of collocation points in the domain
    # x in [-1, 1], t in [0, 1]
    xk, yk = random.split(key, 2)
    x = random.uniform(xk, (N, 1), minval=-1.0, maxval=1.0)
    t = random.uniform(yk, (N, 1), minval=0.0, maxval=1.0)

    return jnp.hstack([x, t])


def sample_ic(key, N):
    """Generate random initial condition points (x, 0) for the PDE."""
    # random uniform distribution of initial condition points in the domain
    # x in [-1, 1], t = 0
    x = random.uniform(key, (N, 1), minval=-1.0, maxval=1.0)
    t = jnp.zeros((N, 1))

    return jnp.hstack([x, t])


def sample_bc(key, N):
    """Generate random boundary condition points (x, t) for the PDE."""
    # random uniform distribution of boundary condition points in the domain
    # x in [-1, 1], t in [0, 1]
    t = random.uniform(key, (N, 1), minval=0.0, maxval=1.0)

    # split into two halves for x = -1 and x = 1
    x1 = -jnp.ones((N // 2, 1))
    x2 = jnp.ones((N - N // 2, 1))

    pts1 = jnp.hstack([x1, t[: N // 2]])
    pts2 = jnp.hstack([x2, t[N // 2 :]])

    return jnp.vstack([pts1, pts2])


## PDE residual
def pde_resid(forward_fn, params, xt):
    """Compute the residual of the given model for the given parameters
    and input.
    """
    x, t = xt

    # u function applies the model's forward pass, used for jax autodiff
    def u_func(x, t):
        return forward_fn(params, jnp.array([x, t]))[0]

    # u value
    u = u_func(x, t)

    # first derivatives
    u_t = grad(u_func, argnums=1)(x, t)
    u_x = grad(u_func, argnums=0)(x, t)

    # second derivatives
    u_xx = grad(lambda xx, tt: grad(u_func, argnums=0)(xx, tt), 0)(x, t)

    # residual of Burgers' PDE
    return u_t + A * u * u_x - NU * u_xx - R * u**2


## Loss function
def make_loss_func(forward_fn):
    """Build a jitted physics-informed loss function for the given model's
    forward pass.
    """

    @jax.jit
    def loss_func(params, colloc, ic, bc):
        """Calculate physics-informed loss of the model."""
        # find residual and loss (MSE) at collocation points
        res = vmap(lambda xt: pde_resid(forward_fn, params, xt))(colloc)
        loss_pde = jnp.mean(res**2)

        # find loss (MSE) at initial condition points based on
        # initial condition: u(x, 0) = -sin(pi*x)
        u_ic = vmap(lambda xt: forward_fn(params, xt)[0])(ic)
        target_ic = -jnp.sin(jnp.pi * ic[:, 0])
        loss_ic = jnp.mean((u_ic - target_ic) ** 2)

        # find loss (MSE) at boundary condition points based on
        # boundary conditions: u(-1, t) = 0 and u(1, t) = 0
        u_bc = vmap(lambda xt: forward_fn(params, xt)[0])(bc)
        loss_bc = jnp.mean(u_bc**2)

        # total loss is sum of PDE, IC and BC losses
        return loss_pde + loss_ic + loss_bc

    return loss_func


## Training loop
def run_training_loop(
    params, loss_func, start_key, n_iters=10000, lr=1e-3, nf=10000, ni=200, nb=200
):
    """Train the given (already-initialised) model parameters against the
    given loss function, starting from start_key. The caller is responsible
    for deriving start_key consistently with how params were initialised.
    """
    # setup and initialise optimiser
    optimiser = optax.adam(lr)
    opt_state = optimiser.init(params)
    losses = []

    # define training step
    @jax.jit
    def step(params, opt_state, coll, ic, bc):
        """Perform a training step: compute physics-informed loss, take
        gradients, update state, and return updated parameters and loss.
        """
        # evaluate loss and gradients at sampled points
        loss, grads = jax.value_and_grad(loss_func)(params, coll, ic, bc)
        # update optimiser state based on loss gradients
        updates, opt_state = optimiser.update(grads, opt_state)
        # apply updates from optimiser to parameters
        params = optax.apply_updates(params, updates)

        return params, opt_state, loss

    # perform n_iters training iterations
    pr_key = start_key
    for i in range(n_iters + 1):
        pr_key, k1, k2, k3 = random.split(pr_key, 4)
        # generate random sample of collocation, initial and boundary points
        coll = sample_colloc(k1, nf)
        ic = sample_ic(k2, ni)
        bc = sample_bc(k3, nb)
        # perform training step
        # update parameters, optimiser state and loss
        params, opt_state, loss = step(params, opt_state, coll, ic, bc)
        losses.append(loss)

        # output loss periodically
        if i % 500 == 0:
            print(f"iter {i}, loss: {loss:.3e}")

    return params, losses


## evaluate solution on grid
def evaluate_solution(forward_fn, params, nx=100, nt=100):
    """Evaluate the approximate solution to the PDE on a grid of points."""
    # generate space-time meshgrid
    # x in [-1, 1], t in [0, 1]
    x = jnp.linspace(-1, 1, nx)
    t = jnp.linspace(0, 1, nt)
    xx, tt = jnp.meshgrid(x, t)
    pts = jnp.stack([xx.ravel(), tt.ravel()], axis=-1)

    # evaluate model at grid points
    u = vmap(lambda xt: forward_fn(params, xt)[0])(pts).reshape(nt, nx)

    return x, t, u
