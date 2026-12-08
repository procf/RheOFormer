"""CPU time of one solution of the constitutive ODEs of the rheometric flows (SI Section E).

    python experiments/computational_cost/time_ode.py --out results/numbers/cost_ode.json

Times the reference solver exactly as used to generate the data (rheoformer/rheometric.py):
jax.experimental.ode.odeint with its default tolerances (rtol = atol = 1.4e-8), float64,
the TEVP and Giesekus right-hand sides and the resolutions of configs/rheometric/*.yaml.
Each solve is jit-compiled once, then timed on 20 distinct GRF inputs (one call per input,
block_until_ready). The GRF draw itself (a 2048-point Cholesky factorization) is excluded:
the timed function receives the GRF values and only interpolates them inside the ODE.
The published values (0.6 and 1.9 ms) were measured on 4 cores of an Intel Xeon Platinum 8276.
The RheOFormer time it is compared with (about 2.5 ms per prediction, batch 1, H200) is the
Table S4 measurement (experiments/neural_operator_baselines/timing.py).
"""

import argparse
import json
import os
import platform
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import config, jit, random  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)
from rheoformer import rheometric  # noqa: E402
from rheoformer.utils import load_config  # noqa: E402

N_GP = 2048  # GRF support points, as in rheometric.gp_sample


def grf_values(key, tmax, grf):
    """The GRF values on the support grid (same construction as rheometric.gp_sample)."""
    x = jnp.linspace(0, tmax, N_GP)
    k = grf["output_scale"] * jnp.exp(-0.5 * ((x[:, None] - x[None, :]) / grf["length_scale"]) ** 2)
    return jnp.dot(jnp.linalg.cholesky(k + 1e-10 * jnp.eye(N_GP)), random.normal(key, (N_GP,)))


def interp(values, tmax):
    x = jnp.linspace(0, tmax, N_GP)
    return lambda t_: jnp.interp(t_, x, values)


def benchmark(solve, inputs):
    jax.block_until_ready(solve(*inputs[0]))  # compile
    times = []
    for args in inputs[1:]:
        t0 = time.perf_counter()
        jax.block_until_ready(solve(*args))
        times.append(1e3 * (time.perf_counter() - t0))
    return dict(ms_mean=float(np.mean(times)), ms_std=float(np.std(times, ddof=1)), n=len(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output JSON")
    parser.add_argument("--n", type=int, default=20, help="timed GRF inputs")
    args = parser.parse_args()
    config.update("jax_enable_x64", True)
    result = {}

    cfg = load_config(os.path.join(REPO, "configs", "rheometric", "tevp.yaml"))
    res, tmax, grf = cfg["data"]["resolution"], cfg["data"]["tmax"], cfg["grf"]
    t = jnp.linspace(0, tmax, res)
    solve = jit(lambda v: rheometric._tevp_solve(interp(v, tmax), t, cfg["material"]))
    keys = random.split(random.PRNGKey(5), args.n + 1)
    result["TEVP"] = dict(resolution=res, tmax=tmax,
                          **benchmark(solve, [(grf_values(k, tmax, grf),) for k in keys]))

    cfg = load_config(os.path.join(REPO, "configs", "rheometric", "giesekus.yaml"))
    res, tmax, grf = cfg["data"]["resolution"], cfg["data"]["tmax"], cfg["grf"]
    t = jnp.linspace(0, tmax, res)
    solve = jit(lambda v11, v22, v12, v21: rheometric._giesekus_solve(
        interp(v11, tmax), interp(v22, tmax), interp(v12, tmax), interp(v21, tmax), t, cfg["material"]))
    inputs = [tuple(grf_values(s, tmax, grf) for s in random.split(k, 4)) for k in keys]
    result["Giesekus"] = dict(resolution=res, tmax=tmax, **benchmark(solve, inputs))

    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    result["meta"] = dict(cpu=cpu, cores=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else
                          os.cpu_count(), jax=jax.__version__, slurm_job=os.environ.get("SLURM_JOB_ID"))
    print(json.dumps(result, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
