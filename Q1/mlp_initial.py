""" Implementation of fully-connected MLP for solving Burgers' equation
"""

import jax
import jax.numpy as jnp
from jax import grad, vmap, random
import optax
import matplotlib.pyplot as plt

## Problem parameters
## PROBLEM: u_t + a u u_x - nu u_xx - r u^2 = 0
A = 1.0
NU = 0.005
R = 0.5

## Network architecture
## For comparison between single layer network, and a reference
## network of 6 hidden layers with 8 neurons each
ref_arch = [2] + [8]*6 + [1]
SL_neurons = [1, 2, 4, 8, 16, 32, 64, 128, 256]

SL_architectures = {
    'single-layer1': [2, 1, 1],
    'single-layer2': [2, 2, 1],
    'single-layer4': [2, 4, 1],
    'single-layer8': [2, 8, 1],
    'single-layer16': [2, 16, 1],
    'single-layer32': [2, 32, 1],
	'single-layer64': [2, 64, 1],
    'single-layer128': [2, 128, 1],
    'single-layer256': [2, 256, 1]
}

## Initialise random parameters for fully-connected MLP
def init_mlp(layers, key):
    """ Set up parameters for a fully-connected MLP.
    """
    params = []
    # generate random keys for each layer
    keys = random.split(key, len(layers) - 1)

    for in_size, out_size, k in zip(layers[:-1], layers[1:], keys):
        w_key, _ = random.split(k)
        # initialise weights as random normal distribution scaled by
        # sqrt(2/(n_in+ n_out))
        # shape (n_in, n_out) for each layer
        w = random.normal(w_key, (in_size, out_size)) \
                * jnp.sqrt(2 / (in_size + out_size))
        # initialise biases as zeros
        # shape (n_out, ) for each layer
        b = jnp.zeros((out_size,))
        params.append((w, b))

    return params

## Forward pass of MLP
def mlp(params, x):
    """ Forward pass of the MLP for each neuron (or array of neurons).
    """
    for w, b in params[:-1]:
        # compute Wx + b and apply tanh activation function
        x = jnp.tanh(jnp.dot(x, w) + b)

	# compute Wx + b for output layer (no activation function)
    w, b = params[-1]

    return jnp.dot(x, w) + b

## PDE residual
def pde_resid(params, xt):
    """ Compute the MLP residual of the MLP for the given parameters and input.
    """
    x, t = xt

    # u function applies MLP, used for jax autodiff
    def u_func(x, t):
        return mlp(params, jnp.array([x, t]))[0]

    # u value
    u = u_func(x, t)

    # first derivatives
    u_t = grad(u_func, argnums=1)(x, t)
    u_x = grad(u_func, argnums=0)(x, t)

    # second derivatives
    u_xx = grad(lambda xx, tt: grad(u_func, argnums=0)(xx, tt), 0)(x, t)

    # residual of Burgers' PDE
    return u_t + A * u * u_x - NU * u_xx - R * u ** 2

## Loss function
@jax.jit
def loss_func(params, colloc, ic, bc):
    """ Calculate physics-informed loss of the MLP.
    """
    # find residual and loss (MSE) at collocation points
    res = vmap(lambda xt: pde_resid(params, xt))(colloc)
    loss_pde = jnp.mean(res ** 2)

	# find loss (MSE) at initial condition points based on
    # initial condition: u(x, 0) = -sin(pi*x)
    u_ic = vmap(lambda xt: mlp(params, xt)[0])(ic)
    target_ic = -jnp.sin(jnp.pi * ic[:, 0])
    loss_ic = jnp.mean((u_ic - target_ic) ** 2)

	# find loss (MSE) at boundary condition points based on
    # boundary conditions: u(-1, t) = 0 and u(1, t) = 0
    u_bc = vmap(lambda xt: mlp(params, xt)[0])(bc)
    loss_bc = jnp.mean(u_bc ** 2)

	# total loss is sum of PDE, IC and BC losses
    return loss_pde + loss_ic + loss_bc

## Sampling data
def sample_colloc(key, N):
    """ Generate random collocation points (x, t) for the PDE.
    """
    # random uniform distribution of collocation points in the domain
    # x in [-1, 1], t in [0, 1]
    xk, yk = random.split(key, 2)
    x = random.uniform(xk, (N, 1), minval=-1.0, maxval=1.0)
    t = random.uniform(yk, (N, 1), minval=0.0, maxval=1.0)

    return jnp.hstack([x, t])

def sample_ic(key, N):
    """ Generate random initial condition points (x, 0) for the PDE.
    """
    # random uniform distribution of initial condition points in the domain
    # x in [-1, 1], t = 0
    x = random.uniform(key, (N, 1), minval=-1.0, maxval=1.0)
    t = jnp.zeros((N, 1))

    return jnp.hstack([x, t])

def sample_bc(key, N):
    """ Generate random boundary condition points (x, t) for the PDE.
    """
    # random uniform distribution of boundary condition points in the domain
    # x in [-1, 1], t in [0, 1]
    t = random.uniform(key, (N, 1), minval=0.0, maxval=1.0)

	# split into two halves for x = -1 and x = 1
    x1 = -jnp.ones((N//2, 1))
    x2 = jnp.ones((N - N//2, 1))

    pts1 = jnp.hstack([x1, t[:N//2]])
    pts2 = jnp.hstack([x2, t[N//2:]])

    return jnp.vstack([pts1, pts2])

def train(PR_key, arch,
          N_ITERS=10000,
          LR=1e-3,
          NF=10000,
          NI=200,
          NB=200):
    layers = arch
    PR_key, subkey = random.split(PR_key)
    parameters = init_mlp(layers, subkey)   # initialise MLP parameters

    # setup and initialise optimiser
    optimiser = optax.adam(LR)
    opt_state = optimiser.init(parameters)
    losses = []

    # define training step
    @jax.jit
    def step(params, opt_state, coll, ic, bc):
        """ Perform step of MLP: compute physics-informed loss, take gradients,
        update state, and return updated parameters and loss.
        """
        # evaluate loss and gradients at sampled points
        loss, grads = jax.value_and_grad(loss_func)(params, coll, ic, bc)
        # update optimiser state based on loss gradients
        updates, opt_state = optimiser.update(grads, opt_state)
        # apply updates from optimiser to parameters
        params = optax.apply_updates(params, updates)

        return params, opt_state, loss

    # perform N MLP training iterations
    for i in range(N_ITERS+1):
        PR_key, k1, k2, k3 = random.split(PR_key, 4)
        # generate random sample of collocation, initial and boundary points
        coll = sample_colloc(k1, NF)
        ic = sample_ic(k2, NI)
        bc = sample_bc(k3, NB)
        # perform training step
        # update parameters, optimiser state and loss
        parameters, opt_state, loss = step(parameters, opt_state, coll, ic, bc)
        losses.append(loss)

        # output loss periodically
        if i % 500 == 0:
            print(f"iter {i}, loss: {loss:.3e}")

    return parameters, losses

## evaluate solution on grid
def evaluate_solution(params, nx=100, nt=100):
    """ Evaluate the solution of the PDE on a grid of points.
    """
    # generate space-time meshgrid
    # x in [-1, 1], t in [0, 1]
    x = jnp.linspace(-1, 1, nx)
    t = jnp.linspace(0, 1, nt)
    xx, tt = jnp.meshgrid(x, t)
    pts = jnp.stack([xx.ravel(), tt.ravel()], axis=-1)

    # evaluate MLP at grid points
    u = vmap(lambda xt: mlp(params, xt)[0])(pts).reshape(nt, nx)

    return x, t, u

if __name__ == "__main__":
    ## Set random seed for reproducibility
    PR_key = random.key(0)

    ## Parameters for training
    N_ITERS = 10000     # number of iterations
    LR = 1e-3           # learning rate
    NF = 10000          # number of collocation points
    NI = 200            # number of initial condition points
    NB = 200            # number of boundary condition points

    ## Train reference model
    print("Training reference model")
    parameters, losses = train(PR_key, ref_arch, N_ITERS, LR, NF, NI, NB)

    # evaluate trained model and store results
    x, t, u = evaluate_solution(parameters)
    ref_result = {'loss': losses, 'x': x, 't': t, 'u': u}

	## Train models for each architecture
    # setup results dictionary
    results = {}
    errors = []
    for name, arch in SL_architectures.items():
        print(f"Training {name} model")
        parameters, losses = train(PR_key, arch, N_ITERS, LR, NF, NI, NB)
        # evaluate trained model and store results
        x, t, u = evaluate_solution(parameters)
        results[name] = {'loss': losses, 'x': x, 't': t, 'u': u}

        # calculate grid norm error
        errors.append(jnp.sqrt(jnp.mean((u - ref_result['u']) ** 2)))

    ## Plot loss convergence for each architecture
    plt.figure()
    plt.semilogy(ref_result['loss'], label='reference')
    for name, res in results.items():
        plt.semilogy(res['loss'], label=name)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('MLP Loss Convergence')
    plt.legend()
    plt.grid()
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    xx, tt = jnp.meshgrid(ref_result['x'], ref_result['t'])
    ax.plot_surface(xx, tt, ref_result['u'], cmap='viridis')
    ax.set_xlabel('x')
    ax.set_ylabel('t')
    ax.set_zlabel('u(x, t)')
    ax.set_title('Reference Solution Surface')
    plt.show()
	## Plot solution surface for each architecture
    for name, res in results.items():
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        xx, tt = jnp.meshgrid(res['x'], res['t'])
        ax.plot_surface(xx, tt, res['u'], cmap='viridis')
        ax.set_xlabel('x')
        ax.set_ylabel('t')
        ax.set_zlabel('u(x, t)')
        ax.set_title(f'{name} Solution Surface')
        plt.show()


    plt.figure()
    for t in jnp.linspace(0, 1, 6):
        idx = int(t * (len(ref_result['t']) - 1))
        plt.plot(ref_result['x'], ref_result['u'][idx, :], label=f't={t:.1f}')
    plt.xlabel('x')
    plt.ylabel('u(x, t)')
    plt.title('Reference Solution Slices at Different Times')
    plt.legend()
    plt.grid()
    plt.show()
    ## Plot solution slices at 0.3 time intervals
    for name, res in results.items():
        plt.figure()
        for t in jnp.linspace(0, 1, 6):
            idx = int(t * (len(res['t']) - 1))
            plt.plot(res['x'], res['u'][idx, :], label=f't={t:.1f}')
        plt.xlabel('x')
        plt.ylabel('u(x, t)')
        plt.title(f'{name} Solution Slices at Different Times')
        plt.legend()
        plt.grid()
        plt.show()

    ## Plot error convergence for each single layer architecture
    plt.figure()
    plt.loglog(SL_neurons, errors, marker='o')
    plt.xlabel('Number of Neurons')
    plt.ylabel('Error against reference')
    plt.title('Grid Norm Error Convergence')
    plt.grid()
    plt.show()
