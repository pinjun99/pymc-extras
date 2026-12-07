import numpy as np
import pymc as pm
import pymc.dims as pmd
import xarray as xr

import pymc_extras as pmx


def test_logp():
    """Compare standard PyMC `with pm.Model()` context API against `pmx.model` decorator
    and a functional syntax. Checks whether the kwarg `coords` can be passed.
    """
    coords = {"obs": ["a", "b"]}

    with pm.Model(coords=coords) as model:
        pm.Normal("x", 0.0, 1.0, dims="obs")

    @pmx.as_model(coords=coords)
    def model_wrapped():
        pm.Normal("x", 0.0, 1.0, dims="obs")

    mw = model_wrapped()

    @pmx.as_model()
    def model_wrapped2():
        pm.Normal("x", 0.0, 1.0, dims="obs")

    mw2 = model_wrapped2(coords=coords)

    @pmx.as_model()
    def model_wrapped3(mu):
        pm.Normal("x", mu, 1.0, dims="obs")

    mw3 = model_wrapped3(0.0, coords=coords)
    mw4 = model_wrapped3(np.array([np.nan]), coords=coords)

    np.testing.assert_equal(model.point_logps(), mw.point_logps())
    np.testing.assert_equal(mw.point_logps(), mw2.point_logps())
    assert mw3["mu"] in mw3.data_vars
    assert "mu" not in mw4


def test_logp_dims():
    """Compare standard dims `with pm.Model()` context API against the
    `pmx.dims.as_model` decorator, including `coords` and data wrapping.
    """
    coords = {"obs": ["a", "b"]}

    with pm.Model(coords=coords) as model:
        x = pmd.Normal("x", 0.0, 1.0, dims="obs")
        pmd.Normal("y", x, 1.0, dims="obs")

    @pmx.dims.as_model(coords=coords)
    def model_wrapped():
        x = pmd.Normal("x", 0.0, 1.0, dims="obs")
        pmd.Normal("y", x, 1.0, dims="obs")

    mw = model_wrapped()

    @pmx.dims.as_model()
    def model_wrapped2():
        x = pmd.Normal("x", 0.0, 1.0, dims="obs")
        pmd.Normal("y", x, 1.0, dims="obs")

    mw2 = model_wrapped2(coords=coords)

    @pmx.dims.as_model()
    def model_wrapped3(mu):
        pmd.Normal("x", mu, 1.0, dims="obs")

    mw3 = model_wrapped3(0.0, coords=coords)

    @pmx.dims.as_model()
    def model_wrapped4(x):
        pmd.Normal("y", x, 1.0)

    x = xr.DataArray([0.0, 0.0], dims=("obs",), coords=coords)
    mw4 = model_wrapped4(x, coords=coords)

    @pmx.dims.as_model()
    def model_wrapped5(arr):
        pmd.Normal("x", 0.0, 1.0, dims="obs")

    mw5 = model_wrapped5(np.array([np.nan]), coords=coords)

    np.testing.assert_equal(model.point_logps(), mw.point_logps())
    np.testing.assert_equal(mw.point_logps(), mw2.point_logps())
    assert mw3["mu"] in mw3.data_vars
    assert "x" in mw4.named_vars
    assert "arr" not in mw5.data_vars


def test_as_model_decorator_coords_survive_repeated_calls():
    """Decorator coords must still be present on every call of the wrapped function."""
    coords = {"obs": ["a", "b"]}

    @pmx.as_model(coords=coords)
    def model_fn():
        pm.Normal("x", 0.0, 1.0, dims="obs")

    first = model_fn()
    second = model_fn()

    assert tuple(first.coords["obs"]) == tuple(coords["obs"])
    assert tuple(second.coords["obs"]) == tuple(coords["obs"])


def test_as_model_call_time_coords_override_without_erasing_decorator_coords():
    """Call-time coords override for that call only and leave decorator coords in place."""
    decorator_coords = {"obs": ["a", "b"], "group": ["g1"]}
    call_coords = {"obs": ["c", "d", "e"]}

    @pmx.as_model(coords=decorator_coords)
    def model_fn():
        pm.Normal("x", 0.0, 1.0, dims="obs")

    overridden = model_fn(coords=call_coords)
    restored = model_fn()

    assert tuple(overridden.coords["obs"]) == tuple(call_coords["obs"])
    assert tuple(overridden.coords["group"]) == tuple(decorator_coords["group"])
    assert tuple(restored.coords["obs"]) == tuple(decorator_coords["obs"])
    assert tuple(restored.coords["group"]) == tuple(decorator_coords["group"])


def test_dims_as_model_decorator_coords_survive_repeated_calls():
    """`pmx.dims.as_model` decorator coords must survive repeated calls.

    Call-time coords override that one call and must not erase the decorator coords.
    """
    coords = {"obs": ["a", "b"], "group": ["g1"]}
    call_coords = {"obs": ["c", "d", "e"]}

    @pmx.dims.as_model(coords=coords)
    def model_fn():
        pmd.Normal("x", 0.0, 1.0, dims="obs")

    first = model_fn()
    second = model_fn()
    overridden = model_fn(coords=call_coords)
    restored = model_fn()

    assert tuple(first.coords["obs"]) == tuple(coords["obs"])
    assert tuple(second.coords["obs"]) == tuple(coords["obs"])
    assert tuple(overridden.coords["obs"]) == tuple(call_coords["obs"])
    assert tuple(overridden.coords["group"]) == tuple(coords["group"])
    assert tuple(restored.coords["obs"]) == tuple(coords["obs"])
    assert tuple(restored.coords["group"]) == tuple(coords["group"])
