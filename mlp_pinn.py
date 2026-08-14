import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib import cm
import optax

N_0 = 100
N_b = 100
N_r = 10_000

tmin, tmax = 0., 1.
xmin, xmax = -1., 1.

## BCs
# u(u, x) = -sin(pi*x)
t_0 = jnp.ones([N_0, 1], dtype=jnp.float32)*tmin
x_0 = np.random.uniform(xmin, xmax, (N_0, 1))
ic_0 = -jnp.sin(jnp.pi * x_0)
IC_0 = jnp.concatenate([t_0, x_0, ic_0], axis=1)

# u(t, -1) = 0
t_b1 = np.random.uniform(tmin, tmax, (N_b, 1))
x_b1 = jnp.ones_like(t_b1)*xmin
bc_1 = jnp.zeros_like(t_b1)
BC_1 = jnp.concatenate([t_b1, x_b1, bc_1], axis=1)

# u(t, 1) = 0
t_b2 = np.random.uniform(tmin, tmax, (N_b, 1))
x_b2 = jnp.ones_like(t_b2)*xmax
bc_2 = jnp.zeros_like(t_b2)
BC_2 = jnp.concatenate([t_b2, x_b2, bc_2], axis=1)

conds = [IC_0, BC_1, BC_2]

## colocation points
t_c = np.random.uniform(tmin, tmax, (N_r, 1))
x_c = np.random.uniform(xmin, xmax, (N_r, 1))
colloc = jnp.concatenate([t_c, x_c], axis=1)

def PDE_loss(t, x, u):
    u_x = lambda t, x: jax.grad(lambda t, x: jnp.sum(u(t, x)), 1)(t, x)
    u_xx = lambda t, x: jax.grad(lambda t, x: jnp.sum(u_x(t, x)), 1)(t, x)
    u_t = lambda t, x: jax.grad(lambda t, x: jnp.sum(u(t, x)), 0)(t, x)
    return u_t(t, x) + u(t, x)*u_x(t, x) - 0.005 * u_xx(t, x) - 0.5 * u(t, x) ** 2

fig = plt.figure(figsize=(10, 10))
cb = plt.scatter(t_0, x_0, c=ic_0, marker='x', vmin=-1, vmax=1,
                 label='u(0, x) = -sin(pi*x)', cmap=colormaps['jet'])
plt.scatter(t_b1, x_b1, c=bc_1, marker='^', vmin=-1, vmax=1,
            label='u(t, -1) = 0', cmap=colormaps['jet'])
plt.scatter(t_b2, x_b2, c=bc_2, marker='o', vmin=-1, vmax=1,
            label='u(t, 1) = 0', cmap=colormaps['jet'])
plt.scatter(t_c, x_c, c='k', marker='.', alpha=0.2,
            label='Collocation points', cmap=colormaps['jet'])

plt.title('Boundary and Collocation Points')
plt.xlabel('t')
plt.ylabel('x')
plt.colorbar(cb)

plt.legend()
plt.show()
