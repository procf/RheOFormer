"""
Data generation for the Thixotropic Elasto-Viscoplastic (TEVP) constitutive model.

The TEVP model describes the coupled evolution of internal structure parameter λ(t)
and shear stress σ₁₂(t) under time-varying shear rate γ̇₁₂(t):

    dσ₁₂/dt = G/(ηs+ηp) · [-σ₁₂ + σy·λ·sign(γ̇) + (ηs + ηp·λ)·γ̇]
    dλ/dt    = k⁺(1-λ) - k⁻·λ·|γ̇|

Training inputs are generated from Gaussian Random Fields (GRFs) to ensure
broad generalization across arbitrary shear protocols.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import random, vmap, jit, config
from jax.experimental.ode import odeint


# ── Default TEVP material parameters ────────────────────────────────────────
DEFAULT_PARAMS = dict(
    G=40.0,       # Elastic modulus [Pa]
    sigma_y=10.0, # Yield stress [Pa]
    eta_s=10.0,   # Solvent viscosity [Pa·s]
    eta_p=5.0,    # Plastic viscosity [Pa·s]
    k_plus=0.1,   # Structure buildup rate [1/s]
    k_minus=0.3,  # Structure breakdown rate [1/s]
)

# ── GRF parameters ──────────────────────────────────────────────────────────
DEFAULT_GRF = dict(
    length_scale=0.2,
    output_scale=1.0,
)


def _rbf_kernel(x1, x2, output_scale, length_scale):
    """Radial basis function (squared-exponential) kernel."""
    diffs = jnp.expand_dims(x1 / length_scale, 1) - jnp.expand_dims(x2 / length_scale, 0)
    return output_scale * jnp.exp(-0.5 * jnp.sum(diffs ** 2, axis=2))


def _gp_sample(key, tmax, output_scale, length_scale, n_gp=2048):
    """Draw a single sample function from a Gaussian process."""
    X = jnp.linspace(0, tmax, n_gp)[:, None]
    K = _rbf_kernel(X, X, output_scale, length_scale)
    L = jnp.linalg.cholesky(K + 1e-10 * jnp.eye(n_gp))
    gp_vals = jnp.dot(L, random.normal(key, (n_gp,)))
    return lambda x: jnp.interp(x, X.flatten(), gp_vals)


def _generate_one_grf_sample(key, res, tmax, params, grf):
    """Generate one (input, output) pair from a GRF shear rate profile."""
    G, sy, es, ep, kp, kn = (
        params["G"], params["sigma_y"], params["eta_s"],
        params["eta_p"], params["k_plus"], params["k_minus"],
    )
    u_fn = _gp_sample(key, tmax, grf["output_scale"], grf["length_scale"])
    t = jnp.linspace(0, tmax, res)

    def odes(y, t_):
        lam, sigma = y
        dlam_dt = kp * (1 - lam) - kn * lam * jnp.abs(u_fn(t_))
        dsigma_dt = G / (es + ep) * (
            -sigma + sy * lam * jnp.sign(u_fn(t_)) + (es + ep * lam) * u_fn(t_)
        )
        return [dlam_dt, dsigma_dt]

    lam, sigma = odeint(odes, [1.0, 0.0], t)
    gdot = vmap(u_fn)(t)
    u = jnp.stack(gdot, axis=-1)           # input: γ̇(t)
    y = jnp.stack([lam, sigma], axis=-1)    # output: [λ(t), σ₁₂(t)]
    return u, y


def generate_grf_data(key, n_samples, res, tmax, params=None, grf=None):
    """
    Generate training/test data from GRF shear rate inputs.

    Args:
        key: JAX PRNG key.
        n_samples: Number of samples to generate.
        res: Temporal resolution (number of time points).
        tmax: Maximum simulation time [s].
        params: TEVP material parameters (dict).
        grf: GRF hyperparameters (dict).

    Returns:
        inputs: ndarray of shape (n_samples, res, 1) — shear rate γ̇₁₂(t).
        outputs: ndarray of shape (n_samples, res, 2) — [λ(t), σ₁₂(t)].
    """
    params = params or DEFAULT_PARAMS
    grf = grf or DEFAULT_GRF
    config.update("jax_enable_x64", True)
    keys = random.split(key, n_samples)
    gen_fn = jit(lambda k: _generate_one_grf_sample(k, res, tmax, params, grf))
    u, y = vmap(gen_fn)(keys)
    config.update("jax_enable_x64", False)
    return np.array(jax.device_get(jnp.float32(u))), np.array(jax.device_get(jnp.float32(y)))


# ── Canonical test protocols ────────────────────────────────────────────────

def _generate_one_oscillatory(key, res, tmax, params, grf):
    """Oscillatory shear with random amplitude and frequency."""
    G, sy, es, ep, kp, kn = (
        params["G"], params["sigma_y"], params["eta_s"],
        params["eta_p"], params["k_plus"], params["k_minus"],
    )

    subkeys = random.split(key, 2)
    amplitude = 0.3 + 1.2 * random.uniform(subkeys[0])   # A in [0.3, 1.5]
    omega = 1.0 + 4.0 * random.uniform(subkeys[1])        # ω in [1.0, 5.0]
    
    u_fn = lambda t_: amplitude * jnp.cos(omega * t_)

    
    # u_fn = lambda t_: jnp.cos(omega * t_)
    t = jnp.linspace(0, tmax, res)

    def odes(y, t_):
        lam, sigma = y
        dlam_dt = kp * (1 - lam) - kn * lam * jnp.abs(u_fn(t_))
        dsigma_dt = G / (es + ep) * (
            -sigma + sy * lam * jnp.sign(u_fn(t_)) + (es + ep * lam) * u_fn(t_)
        )
        return [dlam_dt, dsigma_dt]

    lam, sigma = odeint(odes, [1.0, 0.0], t)
    gdot = vmap(u_fn)(t)
    u = jnp.stack(gdot, axis=-1)
    y = jnp.stack([lam, sigma], axis=-1)
    return u, y


def _generate_one_steady_shear(key, res, tmax, params, grf):
    """Steady shear: constant γ̇ drawn from GP sample magnitude."""
    G, sy, es, ep, kp, kn = (
        params["G"], params["sigma_y"], params["eta_s"],
        params["eta_p"], params["k_plus"], params["k_minus"],
    )
    gp_fn = _gp_sample(key, tmax, grf["output_scale"], grf["length_scale"])
    # rate = gp_fn(0.0)
    # clip_rate = jnp.where(jnp.abs(rate) < 0.3, jnp.sign(rate) * 0.3, rate)
    subkeys = random.split(key, 2)
    sign = 2.0 * jnp.floor(2.0 * random.uniform(subkeys[0])) - 1.0
    magnitude = 0.3 + 1.7 * random.uniform(subkeys[1])
    rate = sign * magnitude
    u_fn = lambda t_: rate
    t = jnp.linspace(0, tmax, res)

    def odes(y, t_):
        lam, sigma = y
        dlam_dt = kp * (1 - lam) - kn * lam * jnp.abs(u_fn(t_))
        dsigma_dt = G / (es + ep) * (
            -sigma + sy * lam * jnp.sign(u_fn(t_)) + (es + ep * lam) * u_fn(t_)
        )
        return [dlam_dt, dsigma_dt]

    lam, sigma = odeint(odes, [1.0, 0.0], t)
    gdot = vmap(u_fn)(t)
    u = jnp.stack(gdot, axis=-1)
    y = jnp.stack([lam, sigma], axis=-1)
    return u, y


def _generate_one_step_down(key, res, tmax, params, grf):
    """Step-down shear: constant rate halved at t = 0.5."""
    G, sy, es, ep, kp, kn = (
        params["G"], params["sigma_y"], params["eta_s"],
        params["eta_p"], params["k_plus"], params["k_minus"],
    )
    gp_fn = _gp_sample(key, tmax, grf["output_scale"], grf["length_scale"])
    u_fn = lambda t_: jnp.abs(gp_fn(0.2)) * jnp.where(t_ < 0.5, 1.0, 0.5)
    t = jnp.linspace(0, tmax, res)

    def odes(y, t_):
        lam, sigma = y
        dlam_dt = kp * (1 - lam) - kn * lam * jnp.abs(u_fn(t_))
        dsigma_dt = G / (es + ep) * (
            -sigma + sy * lam * jnp.sign(u_fn(t_)) + (es + ep * lam) * u_fn(t_)
        )
        return [dlam_dt, dsigma_dt]

    lam, sigma = odeint(odes, [1.0, 0.0], t)
    gdot = vmap(u_fn)(t)
    u = jnp.stack(gdot, axis=-1)
    y = jnp.stack([lam, sigma], axis=-1)
    return u, y


_TEST_GENERATORS = {
    "oscillatory": _generate_one_oscillatory,
    "steady_shear": _generate_one_steady_shear,
    "step_down": _generate_one_step_down,
}


def generate_test_data(key, n_samples, res, tmax, protocol, params=None, grf=None):
    """
    Generate test data for a canonical rheological protocol.

    Args:
        key: JAX PRNG key.
        n_samples: Number of test samples.
        res: Temporal resolution.
        tmax: Maximum simulation time.
        protocol: One of 'oscillatory', 'steady_shear', 'step_down'.
        params: TEVP material parameters.
        grf: GRF hyperparameters (for steady_shear and step_down).

    Returns:
        inputs: ndarray (n_samples, res, 1).
        outputs: ndarray (n_samples, res, 2).
    """
    params = params or DEFAULT_PARAMS
    grf = grf or DEFAULT_GRF
    config.update("jax_enable_x64", True)
    keys = random.split(key, n_samples)

    if protocol == "oscillatory":
        gen_fn = jit(lambda k: _generate_one_oscillatory(k, res, tmax, params, grf))
    elif protocol in ("steady_shear", "step_down"):
        base_fn = _TEST_GENERATORS[protocol]
        gen_fn = jit(lambda k: base_fn(k, res, tmax, params, grf))
    else:
        raise ValueError(f"Unknown protocol: {protocol}. Use: {list(_TEST_GENERATORS)}")

    u, y = vmap(gen_fn)(keys)
    config.update("jax_enable_x64", False)
    return np.array(jax.device_get(jnp.float32(u))), np.array(jax.device_get(jnp.float32(y)))
