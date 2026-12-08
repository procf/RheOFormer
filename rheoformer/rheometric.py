"""Data for the rheometric flows: Gaussian-random-field inputs and exact ODE solutions.

TEVP (Appendix, Eq. A.1-A.2)
    input   shear rate  gdot(t)                                   [samples, res, 1]
    output  structure parameter lambda(t), shear stress sigma12(t)  [samples, res, 2]
Giesekus (Appendix, tau2 = 0)
    input   velocity gradient [du12, du21, du11, du22](t), du_ij = d u_j / d x_i
    output  stress [sigma11, sigma22, sigma12](t)
    In simple shear (du12 != 0) the flow is along x2, so N1 = sigma22 - sigma11.

Every sample is generated from one JAX PRNG key. Data sets are generated with
64-bit arithmetic (as in the paper) and returned as float32 NumPy arrays.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import config, jit, random, vmap
from jax.experimental.ode import odeint

TEVP_PARAMS = dict(G=40.0, sigma_y=10.0, eta_s=10.0, eta_p=5.0, k_plus=0.1, k_minus=0.3)
GIESEKUS_PARAMS = dict(eta_0=1.0, tau=1.0, alpha=0.8)
GRF_PARAMS = dict(length_scale=0.2, output_scale=1.0)


def split_keys(seed, n):
    """n per-sample keys derived from one integer seed (training and test sets)."""
    return random.split(random.PRNGKey(seed), n)


def seed_keys(seeds):
    """One key per sample from explicit integer seeds."""
    return jnp.stack([random.PRNGKey(int(s)) for s in seeds])


def gp_sample(key, tmax, output_scale, length_scale, n_gp=2048):
    """One GRF realization with kernel S * exp(-(t - t')^2 / (2 l^2)), as a function of t."""
    x = jnp.linspace(0, tmax, n_gp)[:, None]
    diffs = jnp.expand_dims(x / length_scale, 1) - jnp.expand_dims(x / length_scale, 0)
    k = output_scale * jnp.exp(-0.5 * jnp.sum(diffs ** 2, axis=2))
    chol = jnp.linalg.cholesky(k + 1e-10 * jnp.eye(n_gp))
    values = jnp.dot(chol, random.normal(key, (n_gp,)))
    return lambda t: jnp.interp(t, x.flatten(), values)


def _vmap_x64(one_sample, keys):
    """Apply one_sample(key) -> (u, y) to every key with 64-bit arithmetic; float32 NumPy out."""
    config.update("jax_enable_x64", True)
    u, y = vmap(jit(one_sample))(keys)
    u, y = np.array(jax.device_get(jnp.float32(u))), np.array(jax.device_get(jnp.float32(y)))
    config.update("jax_enable_x64", False)
    return u, y


# ---------------------------------------------------------------------------
# TEVP
# ---------------------------------------------------------------------------

def _tevp_solve(gdot, t, p):
    def rhs(state, t_):
        lam, sigma = state
        g = gdot(t_)
        dlam = p["k_plus"] * (1 - lam) - p["k_minus"] * lam * jnp.abs(g)
        dsigma = p["G"] / (p["eta_s"] + p["eta_p"]) * (
            -sigma + p["sigma_y"] * lam * jnp.sign(g) + (p["eta_s"] + p["eta_p"] * lam) * g)
        return [dlam, dsigma]

    lam, sigma = odeint(rhs, [1.0, 0.0], t)
    return vmap(gdot)(t)[:, None], jnp.stack([lam, sigma], axis=-1)


def tevp_grf(keys, res, tmax, params=TEVP_PARAMS, grf=GRF_PARAMS):
    """Training data and GRF test data (Fig. 6c uses output_scale = S)."""
    def one(key):
        t = jnp.linspace(0, tmax, res)
        return _tevp_solve(gp_sample(key, tmax, grf["output_scale"], grf["length_scale"]), t, params)
    return _vmap_x64(one, keys)


def tevp_startup_shear(keys, res, tmax, params=TEVP_PARAMS):
    """Startup of steady shear: constant rate +-U(0.3, 2.0) s^-1 (Fig. 6a, S2a, S3a, Table S4 T1)."""
    def one(key):
        k_sign, k_mag = random.split(key, 2)
        rate = (2.0 * jnp.floor(2.0 * random.uniform(k_sign)) - 1.0) * (0.3 + 1.7 * random.uniform(k_mag))
        return _tevp_solve(lambda t_: rate * jnp.ones_like(t_), jnp.linspace(0, tmax, res), params)
    return _vmap_x64(one, keys)


def tevp_oscillatory(keys, res, tmax, params=TEVP_PARAMS):
    """Oscillatory shear A cos(w t), A ~ U(0.3, 1.5) s^-1, w ~ U(1, 5) rad/s (Fig. S2b, S3b)."""
    def one(key):
        k_amp, k_omega = random.split(key, 2)
        amplitude = 0.3 + 1.2 * random.uniform(k_amp)
        omega = 1.0 + 4.0 * random.uniform(k_omega)
        return _tevp_solve(lambda t_: amplitude * jnp.cos(omega * t_), jnp.linspace(0, tmax, res), params)
    return _vmap_x64(one, keys)


def tevp_cosine(res, tmax, amplitude=1.0, omega=3.0, params=TEVP_PARAMS):
    """The single oscillatory test gdot = cos(3t) of Fig. 2(c,d) and Table S4 T2."""
    return _vmap_x64(lambda key: _tevp_solve(lambda t_: amplitude * jnp.cos(omega * t_),
                                             jnp.linspace(0, tmax, res), params),
                     random.split(random.PRNGKey(0), 1))


# ---------------------------------------------------------------------------
# Giesekus
# ---------------------------------------------------------------------------

def _giesekus_solve(du11, du22, du12, du21, t, p):
    eta0, tau, alpha = p["eta_0"], p["tau"], p["alpha"]

    def rhs(sigma, t_):
        s11, s22, s12 = sigma
        gd11, gd22 = 2 * du11(t_), 2 * du22(t_)
        gd12 = du12(t_) + du21(t_)
        w12 = du12(t_) - du21(t_)
        f11 = -tau * (s11 * gd11 + s12 * gd12) + (alpha * tau / eta0) * (s11 ** 2 + s12 ** 2)
        f22 = -tau * (s12 * gd12 + s22 * gd22) + (alpha * tau / eta0) * (s12 ** 2 + s22 ** 2)
        f12 = (-tau * (s11 * gd12 + s12 * gd22 + gd11 * s12 + gd12 * s22) / 2
               + (alpha * tau / eta0) * (s11 * s12 + s12 * s22))
        return [eta0 * gd11 / tau - s11 / tau - w12 * s12 - f11 / tau,
                eta0 * gd22 / tau - s22 / tau + w12 * s12 - f22 / tau,
                eta0 * gd12 / tau - s12 / tau - (w12 * s22 - s11 * w12) / 2 - f12 / tau]

    s11, s22, s12 = odeint(rhs, [0.0, 0.0, 0.0], t)
    u = jnp.stack([vmap(f)(t) for f in (du12, du21, du11, du22)], axis=-1)
    return u, jnp.stack([s11, s22, s12], axis=-1)


def giesekus_grf(keys, res, tmax, params=GIESEKUS_PARAMS, grf=GRF_PARAMS):
    """All four velocity-gradient components drawn independently from the GRF."""
    def one(key):
        k12, k21, k11, k22 = random.split(key, 4)
        gp = lambda k: gp_sample(k, tmax, grf["output_scale"], grf["length_scale"])
        return _giesekus_solve(gp(k11), gp(k22), gp(k12), gp(k21), jnp.linspace(0, tmax, res), params)
    return _vmap_x64(one, keys)


def _constant(rate):
    return lambda t_: rate * jnp.ones_like(t_)


def giesekus_simple_shear(keys, res, tmax, params=GIESEKUS_PARAMS):
    """Startup of simple shear du12 = +-U(0.3, 2.0) s^-1 (Fig. 6a, S4, S5)."""
    def one(key):
        k_sign, k_mag = random.split(key, 2)
        rate = (2.0 * jnp.floor(2.0 * random.uniform(k_sign)) - 1.0) * (0.3 + 1.7 * random.uniform(k_mag))
        zero = _constant(0.0)
        return _giesekus_solve(zero, zero, _constant(rate), zero, jnp.linspace(0, tmax, res), params)
    return _vmap_x64(one, keys)


def giesekus_constant_shear(rate, res, tmax, params=GIESEKUS_PARAMS):
    """Startup of simple shear at one given rate du12 (Fig. S17c)."""
    zero = _constant(0.0)
    return _vmap_x64(lambda key: _giesekus_solve(zero, zero, _constant(rate), zero,
                                                 jnp.linspace(0, tmax, res), params),
                     random.split(random.PRNGKey(0), 1))


def _gp_rate(key, tmax, grf):
    """Constant rate = value at t = 0 of a GRF realization (the tests of Fig. 3)."""
    return gp_sample(random.split(key, 4)[0], tmax, grf["output_scale"], grf["length_scale"])(0.0)


def giesekus_fig3_simple_shear(keys, res, tmax, params=GIESEKUS_PARAMS, grf=GRF_PARAMS):
    """Startup of simple shear with du12 = GRF value at t = 0 (Fig. 3d-f)."""
    def one(key):
        zero = _constant(0.0)
        return _giesekus_solve(zero, zero, _constant(_gp_rate(key, tmax, grf)), zero,
                               jnp.linspace(0, tmax, res), params)
    return _vmap_x64(one, keys)


def giesekus_fig3_extension(keys, res, tmax, params=GIESEKUS_PARAMS, grf=GRF_PARAMS):
    """Startup of planar extension du11 = -du22 = GRF value at t = 0 (Fig. 3a-c)."""
    def one(key):
        rate = _gp_rate(key, tmax, grf)
        zero = _constant(0.0)
        return _giesekus_solve(_constant(rate), _constant(-rate), zero, zero,
                               jnp.linspace(0, tmax, res), params)
    return _vmap_x64(one, keys)
