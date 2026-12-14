import gc

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from cosmologix import likelihoods, tools
from cosmologix.fitter import LikelihoodSum, flatten_vector, unflatten_vector
from cosmologix.parameters import get_cosmo_params

jax.config.update("jax_enable_x64", True)


def test_names():
    from cosmologix.parameters import known_priors

    assert len(set(known_priors())) == len(
        set([k.lower() for k in known_priors()])
    ), f"Conflicting prior names: {known_priors()}"
    from cosmologix.cli_tools import AVAILABLE_PRIORS

    assert sorted(known_priors()) == sorted(AVAILABLE_PRIORS), set(
        known_priors()
    ).symmetric_difference(set(AVAILABLE_PRIORS))


def func_and_derivatives(func, x, jac=False, hessian=False, funcname=""):
    """Test whether jitted and normal version of a function and its derivative are correct"""
    funcs = {"func": func}
    if jac:
        funcs["jac"] = jax.jacfwd(func)
    elif hessian:
        funcs["grad"] = jax.grad(func)
        funcs["hessian"] = jax.hessian(func)
    for label, f in funcs.items():
        print(f"testing {label} of {funcname}")
        fj = jax.jit(f)
        a = f(x)
        b = fj(x)
        assert jnp.isfinite(a).all(), f"{label} of {funcname} as non finite values"
        assert_allclose(a, b, rtol=1e-7, atol=1e-10)


def get_like_func(likelihood, fix=["Omega_k"]):
    params = likelihood.initial_guess(get_cosmo_params())
    fixed = dict([(p, params.pop(p)) for p in fix])
    x = flatten_vector(params)

    R = lambda x: likelihood.weighted_residuals(
        dict(unflatten_vector(params, x), **fixed)
    )
    l = lambda x: likelihood.negative_log_likelihood(
        dict(unflatten_vector(params, x), **fixed)
    )
    return x, l, R


@pytest.mark.slow
def test_likelihoods(fix=["Omega_k"]):
    tools.clear_cache(jit=True)
    priors = {
        "desiu": lambda: likelihoods.DESIDR1(True),
        "desi": likelihoods.DESIDR1,
        "des": likelihoods.DES5yr,
        "dovekie": likelihoods.Dovekie,
        "union3": likelihoods.Union3,
        "union3.1": likelihoods.Union3_1,
        "union3.1_unity17": likelihoods.Union3_1_UNITY17,
        "pantheon+": likelihoods.Pantheonplus,
        "planck": likelihoods.Planck2018,
        # "jla": likelihoods.JLA,  # temporarily disabled: JLA data is on CDS which is down (see issue)
        "BBN": likelihoods.BBNSchoneberg2024,
        "BBNNeff": likelihoods.BBNNeffSchoneberg2024,
        "SH0ES": likelihoods.SH0ES,
    }
    priors["sum"] = lambda: LikelihoodSum(
        [likelihoods.Planck2018(), likelihoods.Union3()]
    )
    for name, likelihood in priors.items():
        x, l, R = get_like_func(likelihood(), fix=fix)
        func_and_derivatives(R, x, jac=True, funcname=f"{name}.wres")
        func_and_derivatives(l, x, funcname=f"{name}.likelihood")
        jax.clear_caches()
        gc.collect()


# if __name__ == "__main__":
#     # test_likelihoods()
#     tools.clear_cache()
#     priors = {
#         "desiu": likelihoods.DESIDR1Prior(True),
#         "desi": likelihoods.DESIDR1Prior(),
#         "desi2u": likelihoods.DESIDR2Prior(True),
#         "desi2": likelihoods.DESIDR2Prior(),
#         "des": likelihoods.DES5yr(),
#         "union3": likelihoods.Union3(),
#         "pantheon+": likelihoods.Pantheonplus(),
#         "planck": likelihoods.Planck2018Prior(),
#         "jla": likelihoods.JLA(),
#         "BBN": likelihoods.BBNSchoneberg2024Prior(),
#         "BBNNeff": likelihoods.BBNNeffSchoneberg2024Prior(),
#     }
#     priors["sum"] = likelihoods.LikelihoodSum([priors["planck"], priors["des"]])
#     from cosmologix.tools import speed_measurement

#     for name, likelihood in priors.items():
#         params = likelihood.initial_guess(get_cosmo_params())
#         # print(name, speed_measurement(likelihood.negative_log_likelihood, params))
#         print(name, speed_measurement(likelihood.weighted_residuals, params))
