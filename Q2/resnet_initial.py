""" ResNet for Burgers' equation """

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

## ResNet architecture
N_BLOCK = 3
BLOCK_SIZE = 8
N_IN = 2
N_OUT = 1

## ResNet initialisation
def init_resnet(n_blocks, block_size, n_in, n_out, key):
    """ Initialise parameters for ResNet with n_block residual blocks,
    each with two layers of block size neurons.
    """
    params = {'blocks': []}
    # generate random keys for each layer
    keys = random.split(key, 3 * n_blocks + 1)
    in_size = n_in

    idx = 0
    for i in range(n_blocks):
        k1, k2, k_skip = keys[idx], keys[idx + 1], keys[idx + 2]
        idx += 3
        # first layer in block is in_size x block_size
        w1 = random.normal(k1, (in_size, block_size)) \
            	* jnp.sqrt(2 / (in_size + block_size))
        b1 = jnp.zeros((block_size,))
        # second layer in block is block_size x block_size
        w2 = random.normal(k2, (block_size, block_size)) \
            	* jnp.sqrt(2 / (block_size + block_size))
        b2 = jnp.zeros((block_size,))
        # skip projection to match input and output sizes
        # (identity if in_size == block_size)
        if in_size != block_size:
            w_skip = random.normal(k_skip, (in_size, block_size)) \
                		* jnp.sqrt(2 / (in_size + block_size))
            b_skip = jnp.zeros((block_size,))
        else:
            w_skip = jnp.eye(block_size)
            b_skip = jnp.zeros((block_size,))
        params['blocks'].append((w1, b1, w2, b2, w_skip, b_skip))
        in_size = block_size

    # final layer in block is block_size x n_out
    w_out = random.normal(keys[-1], (block_size, n_out)) \
        		* jnp.sqrt(2 / (block_size + n_out))
    b_out = jnp.zeros((n_out,))
    params['head'] = (w_out, b_out)

    return params

## Forward pass of ResNet
def resnet(params, x):
    """ Forward pass of the each residual block (F(r) + r), then output layer.
    """
    r = x
    for (w1, b1, w2, b2, w_skip, b_skip) in params['blocks']:
        # compute tanh(W1 tanh(W2 (r) + b1) + b2) + r residual block value
        y = jnp.tanh(jnp.dot(r, w1) + b1)
        y = jnp.dot(y, w2) + b2
        # apply skip projection
        s = jnp.dot(r, w_skip) + b_skip
        r = jnp.tanh(s + y)

	# compute W r + b for output layer (no activation function/ residual)
    w_out, b_out = params['head']

    return jnp.dot(r, w_out) + b_out

## PDE residual for ResNet
def pde_resid(params, xt):
    """ Compute the residual of the ResNet for the given parameters and input.
    """
    x, t = xt

    # u function applies MLP, used for jax autodiff
    def u_func(x, t):
        return resnet(params, jnp.array([x, t]))[0]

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
    """ Calculate physics-informed loss of the ResNet.
    """
    # find residual and loss (MSE) at collocation points
    res = vmap(lambda xt: pde_resid(params, xt))(colloc)
    loss_pde = jnp.mean(res ** 2)

	# find loss (MSE) at initial condition points based on
    # initial condition: u(x, 0) = -sin(pi*x)
    u_ic = vmap(lambda xt: resnet(params, xt)[0])(ic)
    target_ic = -jnp.sin(jnp.pi * ic[:, 0])
    loss_ic = jnp.mean((u_ic - target_ic) ** 2)

	# find loss (MSE) at boundary condition points based on
    # boundary conditions: u(-1, t) = 0 and u(1, t) = 0
    u_bc = vmap(lambda xt: resnet(params, xt)[0])(bc)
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

def train(key, n_block, block_size, n_in, n_out,
          n_iters=10000,
          lr=1e-3,
          nf=10000,
          ni=200,
          nb=200):
    # initialise ResNet parameters
    params = init_resnet(n_block, block_size, n_in, n_out, key)

    # setup and initialise optimiser
    optimiser = optax.adam(lr)
    opt_state = optimiser.init(params)
    losses = []

    # define training step
    @jax.jit
    def step(params, opt_state, coll, ic, bc):
        """ Perform step of ResNet: compute physics-informed loss,
        take gradients, update state, and return updated parameters
        and loss.
        """
        # evaluate loss and gradients at sampled points
        loss, grads = jax.value_and_grad(loss_func)(params, coll, ic, bc)
        # update optimiser state based on loss gradients
        updates, opt_state = optimiser.update(grads, opt_state)
        # apply updates from optimiser to parameters
        params = optax.apply_updates(params, updates)

        return params, opt_state, loss

    # perform n_iters MLP training iterations
    pr_key = key
    for i in range(n_iters+1):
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
def evaluate_solution(params, nx=100, nt=100):
    """ Evaluate the approximate solution to the PDE on a grid of points.
    """
    # generate space-time meshgrid
    # x in [-1, 1], t in [0, 1]
    x = jnp.linspace(-1, 1, nx)
    t = jnp.linspace(0, 1, nt)
    xx, tt = jnp.meshgrid(x, t)
    pts = jnp.stack([xx.ravel(), tt.ravel()], axis=-1)

    # evaluate MLP at grid points
    u = vmap(lambda xt: resnet(params, xt)[0])(pts).reshape(nt, nx)

    return x, t, u

if __name__ == "__main__":
    ## Set random seed for reproducibility
    key = random.key(0)

    ## Train ResNet model
    print("Training...")
    parameters, losses = train(key, N_BLOCK, BLOCK_SIZE, N_IN, N_OUT)

    # evaluate trained model and store results
    x, t, u = evaluate_solution(parameters)

    ## Plot loss convergence for each architecture
    plt.figure()
    plt.semilogy(losses)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('ResNet Loss Convergence')
    plt.legend()
    plt.grid()
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    xx, tt = jnp.meshgrid(x, t)
    ax.plot_surface(xx, tt, u, cmap='viridis')
    ax.set_xlabel('x')
    ax.set_ylabel('t')
    ax.set_zlabel('u(x, t)')
    ax.set_title('ResNet Solution Surface')
    plt.show()

    plt.figure()
    for ti in jnp.linspace(0, 1, 6):
        idx = int(ti * (len(t) - 1))
        plt.plot(x, u[idx, :], label=f't={ti:.1f}')
    plt.xlabel('x')
    plt.ylabel('u(x, t)')
    plt.title('ResNet Solution Slices at Different Times')
    plt.legend()
    plt.grid()
    plt.show()
