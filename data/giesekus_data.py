"""
Data generation for the Giesekus constitutive model (tensorial, 2D).

The Giesekus model describes nonlinear viscoelastic behavior through the
upper-convected derivative with a mobility factor α:

    σ + τ₁·∇σ + (α/G₀)·σ·σ = G₀τ₁·(γ̇ + τ₂·∇γ̇)

The 2D tensorial system has:
  - Inputs:  velocity gradient components [∇u₁₂, ∇u₂₁, ∇u₁₁, ∇u₂₂]
  - Outputs: stress components [σ₁₁, σ₂₂, σ₁₂]

Training data uses random GRF realizations for all four velocity gradient
components. Test data uses canonical flow protocols (extensional, pure shear,
simple shear) with constant deformation rates.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import random, vmap, jit, config
from jax.experimental.ode import odeint


# ── Default Giesekus parameters ─────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    eta_0=1.0,    # Total viscosity η₀ = G₀·τ₁
    tau=1.0,      # Relaxation time τ₁ [s]
    alpha=0.8,    # Mobility factor
)

DEFAULT_GRF = dict(
    length_scale=0.2,
    output_scale=1.0,
)


def _rbf_kernel(x1, x2, output_scale, length_scale):
    diffs = jnp.expand_dims(x1 / length_scale, 1) - jnp.expand_dims(x2 / length_scale, 0)
    return output_scale * jnp.exp(-0.5 * jnp.sum(diffs ** 2, axis=2))


def _gp_sample(key, tmax, output_scale, length_scale, n_gp=2048):
    X = jnp.linspace(0, tmax, n_gp)[:, None]
    K = _rbf_kernel(X, X, output_scale, length_scale)
    L = jnp.linalg.cholesky(K + 1e-10 * jnp.eye(n_gp))
    gp_vals = jnp.dot(L, random.normal(key, (n_gp,)))
    return lambda x: jnp.interp(x, X.flatten(), gp_vals)


def _giesekus_odes(sigma, t, u_fn11, u_fn22, u_fn12, u_fn21, eta_0, tau, alpha):
    """
    Right-hand side of the 2D Giesekus constitutive ODE.

    Returns d[σ₁₁, σ₂₂, σ₁₂]/dt.
    """
    s11, s22, s12 = sigma

    gd11 = 2 * u_fn11(t)
    gd22 = 2 * u_fn22(t)
    gd12 = u_fn12(t) + u_fn21(t)
    w12 = u_fn12(t) - u_fn21(t)

    # Quadratic (Giesekus) nonlinearity
    F11 = -tau * (s11 * gd11 + s12 * gd12) + (alpha * tau / eta_0) * (s11 ** 2 + s12 ** 2)
    F22 = -tau * (s12 * gd12 + s22 * gd22) + (alpha * tau / eta_0) * (s12 ** 2 + s22 ** 2)
    F12 = (
        -tau * (s11 * gd12 + s12 * gd22 + gd11 * s12 + gd12 * s22) / 2
        + (alpha * tau / eta_0) * (s11 * s12 + s12 * s22)
    )

    ds11 = eta_0 * gd11 / tau - s11 / tau - w12 * s12 - F11 / tau
    ds22 = eta_0 * gd22 / tau - s22 / tau + w12 * s12 - F22 / tau
    ds12 = eta_0 * gd12 / tau - s12 / tau - (w12 * s22 - s11 * w12) / 2 - F12 / tau
    return [ds11, ds22, ds12]


# ── GRF-based training data ────────────────────────────────────────────────

def _generate_one_grf_sample(key, res, tmax, params, grf):
    """Generate one sample with all four GRF velocity gradient components."""
    eta_0, tau, alpha = params["eta_0"], params["tau"], params["alpha"]
    subkeys = random.split(key, 4)
    t = jnp.linspace(0, tmax, res)

    u_fn12 = _gp_sample(subkeys[0], tmax, grf["output_scale"], grf["length_scale"])
    u_fn21 = _gp_sample(subkeys[1], tmax, grf["output_scale"], grf["length_scale"])
    u_fn11 = _gp_sample(subkeys[2], tmax, grf["output_scale"], grf["length_scale"])
    u_fn22 = _gp_sample(subkeys[3], tmax, grf["output_scale"], grf["length_scale"])

    def odes(sigma, t_):
        return _giesekus_odes(sigma, t_, u_fn11, u_fn22, u_fn12, u_fn21, eta_0, tau, alpha)

    s11, s22, s12 = odeint(odes, [0.0, 0.0, 0.0], t)

    v12 = vmap(u_fn12)(t)
    v21 = vmap(u_fn21)(t)
    v11 = vmap(u_fn11)(t)
    v22 = vmap(u_fn22)(t)

    u = jnp.stack([v12, v21, v11, v22], axis=-1)   # [res, 4]
    y = jnp.stack([s11, s22, s12], axis=-1)         # [res, 3]
    return u, t, y


def generate_grf_data(key, n_samples, res, tmax, params=None, grf=None):
    """
    Generate training/test data from GRF velocity gradient inputs.

    Args:
        key: JAX PRNG key.
        n_samples: Number of samples.
        res: Temporal resolution.
        tmax: Maximum simulation time [s].

    Returns:
        inputs: ndarray (n_samples, res, 4) — [∇u₁₂, ∇u₂₁, ∇u₁₁, ∇u₂₂].
        outputs: ndarray (n_samples, res, 3) — [σ₁₁, σ₂₂, σ₁₂].
    """
    params = params or DEFAULT_PARAMS
    grf = grf or DEFAULT_GRF
    config.update("jax_enable_x64", True)
    keys = random.split(key, n_samples)
    gen_fn = jit(lambda k: _generate_one_grf_sample(k, res, tmax, params, grf))
    u, t, y = vmap(gen_fn)(keys)
    config.update("jax_enable_x64", False)
    return (
        np.array(jax.device_get(jnp.float32(u))),
        np.array(jax.device_get(jnp.float32(y))),
    )


# ── Canonical test protocols ────────────────────────────────────────────────

def _generate_one_extensional(key, res, tmax, params, grf):
    """
    Pure extensional flow: ∇u₁₁ = const, ∇u₂₂ = -∇u₁₁, ∇u₁₂ = ∇u₂₁ = 0.
    """
    eta_0, tau, alpha = params["eta_0"], params["tau"], params["alpha"]
    gp_fn = _gp_sample(key, tmax, grf["output_scale"], grf["length_scale"])
    rate = gp_fn(0.0)  # constant extensional rate

    u_fn11 = lambda t_: rate
    u_fn22 = lambda t_: -rate
    u_fn12 = lambda t_: 0.0
    u_fn21 = lambda t_: 0.0

    t = jnp.linspace(0, tmax, res)

    def odes(sigma, t_):
        return _giesekus_odes(sigma, t_, u_fn11, u_fn22, u_fn12, u_fn21, eta_0, tau, alpha)

    s11, s22, s12 = odeint(odes, [0.0, 0.0, 0.0], t)
    u = jnp.stack([vmap(u_fn12)(t), vmap(u_fn21)(t), vmap(u_fn11)(t), vmap(u_fn22)(t)], axis=-1)
    y = jnp.stack([s11, s22, s12], axis=-1)
    return u, t, y


def _generate_one_pure_shear(key, res, tmax, params, grf):
    """
    Pure shear flow: ∇u₁₂ = ∇u₂₁ = const, ∇u₁₁ = ∇u₂₂ = 0.
    """
    eta_0, tau, alpha = params["eta_0"], params["tau"], params["alpha"]
    gp_fn = _gp_sample(key, tmax, grf["output_scale"], grf["length_scale"])
    rate = gp_fn(0.0)

    u_fn11 = lambda t_: 0.0
    u_fn22 = lambda t_: 0.0
    u_fn12 = lambda t_: rate
    u_fn21 = lambda t_: rate

    t = jnp.linspace(0, tmax, res)

    def odes(sigma, t_):
        return _giesekus_odes(sigma, t_, u_fn11, u_fn22, u_fn12, u_fn21, eta_0, tau, alpha)

    s11, s22, s12 = odeint(odes, [0.0, 0.0, 0.0], t)
    u = jnp.stack([vmap(u_fn12)(t), vmap(u_fn21)(t), vmap(u_fn11)(t), vmap(u_fn22)(t)], axis=-1)
    y = jnp.stack([s11, s22, s12], axis=-1)
    return u, t, y


def _generate_one_simple_shear(key, res, tmax, params, grf):
    """
    Simple shear flow: ∇u₁₂ = const, ∇u₂₁ = ∇u₁₁ = ∇u₂₂ = 0.
    """
    eta_0, tau, alpha = params["eta_0"], params["tau"], params["alpha"]
    gp_fn = _gp_sample(key, tmax, grf["output_scale"], grf["length_scale"])
    # rate = gp_fn(0.0)
    # clip_rate = jnp.where(jnp.abs(rate) < 0.3, jnp.sign(rate) * 0.3, rate)
    subkeys = random.split(key, 2)
    sign = 2.0 * jnp.floor(2.0 * random.uniform(subkeys[0])) - 1.0
    magnitude = 0.3 + 1.7 * random.uniform(subkeys[1])
    rate = sign * magnitude

    u_fn11 = lambda t_: 0.0
    u_fn22 = lambda t_: 0.0
    u_fn12 = lambda t_: rate
    u_fn21 = lambda t_: 0.0

    t = jnp.linspace(0, tmax, res)

    def odes(sigma, t_):
        return _giesekus_odes(sigma, t_, u_fn11, u_fn22, u_fn12, u_fn21, eta_0, tau, alpha)

    s11, s22, s12 = odeint(odes, [0.0, 0.0, 0.0], t)
    u = jnp.stack([vmap(u_fn12)(t), vmap(u_fn21)(t), vmap(u_fn11)(t), vmap(u_fn22)(t)], axis=-1)
    y = jnp.stack([s11, s22, s12], axis=-1)
    return u, t, y


_TEST_GENERATORS = {
    "extensional": _generate_one_extensional,
    "pure_shear": _generate_one_pure_shear,
    "simple_shear": _generate_one_simple_shear,
}


def generate_test_data(key, n_samples, res, tmax, protocol, params=None, grf=None):
    """
    Generate test data for a canonical flow protocol.

    Args:
        protocol: One of 'extensional', 'pure_shear', 'simple_shear'.

    Returns:
        inputs: ndarray (n_samples, res, 4).
        outputs: ndarray (n_samples, res, 3).
    """
    params = params or DEFAULT_PARAMS
    grf = grf or DEFAULT_GRF
    config.update("jax_enable_x64", True)
    keys = random.split(key, n_samples)
    base_fn = _TEST_GENERATORS.get(protocol)
    if base_fn is None:
        raise ValueError(f"Unknown protocol: {protocol}. Use: {list(_TEST_GENERATORS)}")
    gen_fn = jit(lambda k: base_fn(k, res, tmax, params, grf))
    u, t, y = vmap(gen_fn)(keys)
    config.update("jax_enable_x64", False)
    return (
        np.array(jax.device_get(jnp.float32(u))),
        np.array(jax.device_get(jnp.float32(y))),
    )
