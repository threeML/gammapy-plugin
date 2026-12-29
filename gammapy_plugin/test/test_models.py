from itertools import pairwise
from unittest.mock import Mock

import astropy.units as u
import numpy as np
import pytest
from astromodels.core.sky_direction import SkyDirection
from astromodels.functions import (
    Gaussian_on_sphere,
    Log_parabola,
    Powerlaw,
    StepFunction,
)
from gammapy.modeling.models import SpectralModel

from gammapy_plugin.models import (
    PointSourceModelConverted,
    SpatialModelConverted,
    SpectralModelConverted,
)


def _per_bin_integral(functions, edges, unit):
    return u.Quantity(
        [
            sum(f.integrate(lo, hi).to_value(unit) for f in functions)
            for lo, hi in pairwise(edges)
        ],
        unit,
    )


def test_spectral_model_converted():
    pl = Powerlaw()
    with pytest.raises(ValueError):
        SpectralModelConverted(pl)
    with pytest.raises(ValueError):
        spec = SpectralModelConverted(pl)
    pl.set_units(u.TeV, u.Unit("TeV-1 cm-2 s-1"))
    spec = SpectralModelConverted(pl)
    x = 0.5 * u.TeV
    para_dict = {}
    for v in pl.parameters.values():
        para_dict[v.path] = v
    assert spec.evaluate(x, **para_dict) == pl(x)
    x = np.ones(10).reshape((2, 5)) * 0.5 * u.TeV
    assert np.all(spec.evaluate(x, **para_dict) == pl(x))

    pl1 = Powerlaw()
    pl2 = Powerlaw()
    pl1.set_units(u.TeV, u.Unit("TeV-1 cm-2 s-1"))
    pl2.set_units(u.TeV, u.Unit("TeV-1 cm-2 s-1"))

    spec_comps = SpectralModelConverted([pl1, pl2])
    x = 0.5 * u.TeV
    para_dict = {}
    for pl_x in [pl1, pl2]:
        for v in pl_x.parameters.values():
            para_dict[v.path] = v
    assert spec_comps.evaluate(x, **para_dict) == pl1(x) + pl2(x)
    x = np.ones(10).reshape((2, 5)) * 0.5 * u.TeV
    assert np.all(spec_comps.evaluate(x, **para_dict) == pl1(x) + pl2(x))

    with pytest.raises(ValueError):
        pl2 = Powerlaw()
        spec_comps = SpectralModelConverted([pl1, pl2])

    with pytest.raises(u.UnitConversionError):
        pl2 = Powerlaw()
        pl2.set_units(u.TeV, None)
        spec_comps = SpectralModelConverted([pl1, pl2])
    with pytest.raises(u.UnitConversionError):
        pl2 = Powerlaw()
        pl2.set_units(u.s, u.Unit("TeV-1 cm-2 s-1"))
        spec_comps = SpectralModelConverted([pl1, pl2])
    with pytest.raises(u.UnitConversionError):
        pl2 = Powerlaw()
        pl2.set_units(u.TeV, u.Unit("cm-2 s-1"))
        spec_comps = SpectralModelConverted([pl1, pl2])
    with pytest.raises(TypeError):
        SpectralModelConverted([pl1, "a string"])
    with pytest.raises(NotImplementedError):
        string = "a string"
        SpectralModelConverted(string)


def test_spectral_model_integral_preserves_integral_units():
    pl = Powerlaw()
    pl.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    spec = SpectralModelConverted(pl)

    energy_min = np.array([1.0, 2.0]) * u.TeV
    energy_max = np.array([2.0, 4.0]) * u.TeV
    result = spec.integral(energy_min, energy_max)

    expected = u.Quantity(
        [
            pl.integrate(lo, hi).to_value(spec._integral_unit)
            for lo, hi in zip(energy_min, energy_max, strict=True)
        ],
        spec._integral_unit,
    )
    assert result.unit == spec._integral_unit
    assert np.allclose(result.value, expected.value)

    scalar_result = spec.integral(1 * u.TeV, 2 * u.TeV)
    assert scalar_result.isscalar
    assert scalar_result.unit == spec._integral_unit
    assert np.isclose(scalar_result.value, expected[0].value)


def test_spectral_model_integral_multiple_components():
    components = [Powerlaw(), Powerlaw()]
    for component in components:
        component.set_units(u.TeV, u.Unit("TeV-1 cm-2 s-1"))
    spec = SpectralModelConverted(components)

    actual = spec.integral(1 * u.TeV, 2 * u.TeV)
    expected = sum(
        (component.integrate(1 * u.TeV, 2 * u.TeV) for component in components),
        0 * spec._integral_unit,
    )

    assert actual.unit == spec._integral_unit
    assert np.isclose(actual.value, expected.to_value(spec._integral_unit))


def test_spectral_model_integral_uses_vectorised_analytic_integral(monkeypatch):
    pl = Powerlaw()
    pl.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    spec = SpectralModelConverted(pl)

    numeric = Mock()
    monkeypatch.setattr(SpectralModel, "integral", numeric)
    edges = np.geomspace(0.1, 100, 21) * u.TeV
    result = spec.integral(edges[:-1], edges[1:])
    assert result.shape == (20,)
    numeric.assert_not_called()


def test_spectral_model_integral_numeric_fallback():
    lp = Log_parabola()
    lp.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    lp.piv.value = 1e9
    lp.alpha.value = -2.5
    lp.beta.value = 0.2
    spec = SpectralModelConverted(lp)

    edges = np.geomspace(0.5, 50, 11) * u.TeV
    result = spec.integral(edges[:-1], edges[1:])
    expected = _per_bin_integral([lp], edges, spec._integral_unit)
    assert result.unit == spec._integral_unit
    assert np.allclose(result.value, expected.value, rtol=1e-4)

    # gammapy integration options are accepted, not passed on to scipy
    spec.integral(edges[:-1], edges[1:], ndecade=50)


def test_spectral_model_integral_composite_function():
    pl1 = Powerlaw()
    pl2 = Powerlaw()
    pl2.index.value = -2.5
    composite = pl1 + pl2
    composite.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    spec = SpectralModelConverted(composite)

    edges = np.geomspace(0.5, 50, 11) * u.TeV
    result = spec.integral(edges[:-1], edges[1:])
    pl1.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    pl2.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    expected = _per_bin_integral([pl1, pl2], edges, spec._integral_unit)
    assert np.allclose(result.value, expected.value, rtol=1e-4)


def test_spectral_model_integral_scalar_only_analytic_integral():
    # StepFunction.integral uses `if a > b`, which fails on arrays
    step = StepFunction()
    step.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    step.upper_bound.value = 1e12
    spec = SpectralModelConverted(step)

    edges = np.geomspace(0.5, 50, 11) * u.TeV
    assert spec._analytic_integral(edges[:-1], edges[1:]) is None
    result = spec.integral(edges[:-1], edges[1:])
    expected = _per_bin_integral([step], edges, spec._integral_unit)
    assert np.allclose(result.value, expected.value, rtol=1e-4)


def test_spectral_model_integral_wrong_shape_falls_back():
    pl = Powerlaw()
    pl.set_units(u.keV, u.Unit("keV-1 cm-2 s-1"))
    spec = SpectralModelConverted(pl)
    edges = np.geomspace(0.5, 50, 11) * u.TeV
    expected = _per_bin_integral([pl], edges, spec._integral_unit)

    pl.integral = lambda a, b: 1.0
    assert spec._analytic_integral(edges[:-1], edges[1:]) is None
    result = spec.integral(edges[:-1], edges[1:])
    assert np.allclose(result.value, expected.value, rtol=1e-4)


def test_spatial_model_converted():
    gauss = Gaussian_on_sphere()
    from astromodels.core.parameter_transformation import LogarithmicTransformation

    gauss.sigma.value = 1.0
    gauss.sigma._transformation = LogarithmicTransformation()
    SpatialModelConverted(gauss)
    with pytest.raises(TypeError):
        SpatialModelConverted("a string")
    # FIXME:


def test_point_spatial_model_converted():
    sd = SkyDirection(ra=360, dec=0)
    sd.parameters["ra"].free = True
    PointSourceModelConverted(sd, frame="icrs")
    with pytest.raises(NotImplementedError):
        PointSourceModelConverted(sd, frame="fk5")
    with pytest.raises(TypeError):
        PointSourceModelConverted("a string", frame="icrs")
