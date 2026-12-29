---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.6
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Joint HAWC and H.E.S.S. Fit

In this example we are going to fit the Crab nebula using public data from
HAWC and H.E.S.S. jointly.

<div class="alert alert-block alert-warning">
<b>WARNING:</b> We need to use `pandas<3.0.0` in the following to work with the HAWC public data.
</div>

We are using the HAWC accelerated likelihood plugin (HAL) for 3ML in the following for HAWC data and the gammapy-plugin for the H.E.S.S. data.

For the HAWC data we follow the [HAL Example](https://threeml.readthedocs.io/en/stable/notebooks/hal_example.html) from the threeML documentation.

Please keep in mind that these are public datasets, in case of the HAWC data with "outdated" response functions, and we are doing very basic stuff with them.

## Setup HAWC Data

First we are gonna download the public Crab data from the HAWC website.
```python
%matplotlib inline

import hashlib
import os
import warnings

import requests

HAWC_URL = "https://data.hawc-observatory.org/datasets/crab_data/public_data/crab_2017/"
# SHA-256 checksums of the public files, so a corrupted or tampered download is
# never used
HAWC_SHA256 = {
    "HAWC_9bin_507days_crab_data.hd5": (
        "bcec1fa800283604e655921983f617960c84e2c2d1733117a057d6331be192f4"
    ),
    "HAWC_9bin_507days_crab_response.hd5": (
        "4e5ca3bbcf3d43b4a0eef2ad0c8daf0ed3b1706aa8f2bf97799d89ce7a39e1a2"
    ),
}


def sha256sum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url):
    try:
        req = requests.get(url, timeout=60)
    except requests.exceptions.SSLError:
        # The HAWC server does not send its intermediate certificate, so the
        # TLS chain cannot be verified with the default CA bundle. The SHA-256
        # check below guarantees the file content instead.
        warnings.warn("Could not verify the TLS certificate, relying on SHA-256")
        req = requests.get(url, timeout=60, verify=False)
    req.raise_for_status()
    return req.content


def get_hawc_file(filename, odir="./", overwrite=False):
    path = os.path.join(odir, filename)
    expected = HAWC_SHA256[filename]

    if overwrite or not os.path.exists(path) or sha256sum(path) != expected:
        content = download(HAWC_URL + filename)
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f"Checksum mismatch for downloaded {filename}")
        with open(path + ".part", "wb") as f:
            f.write(content)
        os.replace(path + ".part", path)

    return path


maptree = "HAWC_9bin_507days_crab_data.hd5"
response = "HAWC_9bin_507days_crab_response.hd5"
odir = "./"
```

Let's read it in!

```python
maptree = get_hawc_file(maptree, odir)
response = get_hawc_file(response, odir)
```

Okay, the next step is to create the `HAL` instance and define a ROI.

```python
from hawc_hal import HAL, HealpixConeROI
import matplotlib.pyplot as plt

ra_crab, dec_crab = 83.63, 22.02
data_radius = 3.0  # in degree
model_radius = 8.0  # in degree

roi = HealpixConeROI(
    data_radius=data_radius, model_radius=model_radius, ra=ra_crab, dec=dec_crab
)

# Instance the plugin
hawc = HAL("HAWC", maptree, response, roi, flat_sky_pixels_size=0.1, set_transits=None)

# Use from bin 1 to bin 9
hawc.set_active_measurements(1, 9)
```

## Setup the H.E.S.S. data

Use the gammapy workflow to create a spectrum dataset of the publich H.E.S.S. data.
This is exactly the same as in the [Crab Spectrum](./crab_spectrum.html) example - check
it out!

```python
import astropy.units as u
import matplotlib.pyplot as plt
from astropy.coordinates import Angle, SkyCoord
from gammapy.data import DataStore
from gammapy.datasets import Datasets, SpectrumDataset
from gammapy.makers import (
    ReflectedRegionsBackgroundMaker,
    SafeMaskMaker,
    SpectrumDatasetMaker,
)
from gammapy.maps import MapAxis, RegionGeom, WcsGeom
from regions import CircleSkyRegion
from threeML import BayesianAnalysis, plot_spectra
from threeML.data_list import DataList

from gammapy_plugin.converter import AstromodelConverter
from gammapy_plugin.gammapy_like import GammapyLike
```

```python
datastore = DataStore.from_dir("$GAMMAPY_DATA/hess-dl3-dr1/")
obs_ids = [23523, 23526, 23559, 23592]
observations = datastore.get_observations(obs_ids)
```

```python
target_position = SkyCoord(ra=83.63, dec=22.01, unit="deg", frame="icrs")

on_region_radius = Angle("0.11 deg")
on_region = CircleSkyRegion(center=target_position.galactic, radius=on_region_radius)
exclusion_region = CircleSkyRegion(
    center=SkyCoord(183.604, -8.708, unit="deg", frame="galactic"),
    radius=0.5 * u.deg,
)

skydir = target_position.galactic
geom = WcsGeom.create(
    npix=(150, 150), binsz=0.05, skydir=skydir, proj="TAN", frame="galactic"
)

exclusion_mask = ~geom.region_mask([exclusion_region])
energy_axis = MapAxis.from_energy_bounds(
    0.1, 40, nbin=10, per_decade=True, unit="TeV", name="energy"
)
energy_axis_true = MapAxis.from_energy_bounds(
    0.05, 100, nbin=20, per_decade=True, unit="TeV", name="energy_true"
)

geom = RegionGeom.create(region=on_region, axes=[energy_axis])
dataset_empty = SpectrumDataset.create(geom=geom, energy_axis_true=energy_axis_true)

dataset_maker = SpectrumDatasetMaker(
    containment_correction=True, selection=["counts", "exposure", "edisp"]
)
bkg_maker = ReflectedRegionsBackgroundMaker(exclusion_mask=exclusion_mask)

safe_mask_maker = SafeMaskMaker(methods=["aeff-max"], aeff_percent=10)
datasets = Datasets()

for obs_id, observation in zip(obs_ids, observations):
    dataset = dataset_maker.run(dataset_empty.copy(name=str(obs_id)), observation)
    dataset_on_off = bkg_maker.run(dataset, observation)
    dataset_on_off = safe_mask_maker.run(dataset_on_off, observation)
    datasets.append(dataset_on_off)

gl = GammapyLike("hess", sources="crab")
gl.set_datasets(datasets, "stacked")
```
Perfect now we have our `gammapy` datasets for the H.E.S.S. data!

## Modeling
We will simply use a `Log_parabola` to model the spectrum of the crab, just to show
that this works. Don't forget the priors, when doing a Bayesian analysis.

We are purposely putting tight priors on them so our MCMC will be a bit faster for the purpose of this tutorial

```python
from astromodels.core.model import Model
from astromodels.functions import Log_parabola, Log_uniform_prior, Uniform_prior
from astromodels.sources import PointSource

logp = Log_parabola()
ps = PointSource(
    source_name="crab",
    ra=target_position.ra.deg,
    dec=target_position.dec.deg,
    spectral_shape=logp,
)
logp.K.prior = Log_uniform_prior(
    lower_bound=1e-22, upper_bound=1e-20
)  # this is in keV-1 cm-2 s-1
logp.K = 1e-11 * u.Unit("TeV-1 cm-2 s-1")
logp.piv = 7 * u.TeV
logp.piv.free = False
logp.alpha.prior = Uniform_prior(
    lower_bound=-4, upper_bound=-1
)  # we now that the Crab spectrum has a negative index ;)
logp.alpha = -2
logp.beta.prior = Uniform_prior(lower_bound=0, upper_bound=1)  # we also now it's convex
logp.beta = 0.1

model = Model(ps)
model
```
Nice - nearly there.

## Sampling
We now initialize an `BayesianAnalysis` that links the model to the data and handles
the sampling.
We use `emcee` as a sampler which is always installed when installing `3ML`.

```python
ba = BayesianAnalysis(model, DataList(gl, hawc))
ba.set_sampler("emcee")
ba.sampler.setup(n_iterations=400, n_burn_in=100)
```
Nothing failed, so we are good to sample! Depending on your machine this might take quiet some time ...

```python
ba.sample()
res = ba.results
```

## Checking the Results

We now have the result an can take a look at what the corner plots look like:
```python
_ = res.corner_plot()
```

Nice :) We got reasonable values - Please be aware that the normalization is in `keV-1 cm-2 s-1` and our pivot value was set to `7 TeV`

```python
from threeML import display_spectrum_model_counts
```

With the `display_spectrum_model_counts` we can check out the forward folded count space spectrum, which do indeed look not too bad. However we see that our model seems to underestimate the source at lower energies

```python
_ = display_spectrum_model_counts(ba)
```

We can do something similar with the HAWC data

```python
fig = hawc.display_spectrum()
```

We can also directly check the residual maps with the HAL plugin

```python
fig = hawc.display_fit(smoothing_kernel_sigma=0.01, display_colorbar=True)
```

And create a 2D map of our modelled source

```python
hawc.display_stacked_image()
```

But we can also check out the physical SED, `threeML` does the uncertainty handling for us and this actually does look reasonable when compared to literature spectra

```python
from threeML.io.plotting.model_plot import plot_spectra

_ = plot_spectra(
    res,
    ene_min=0.1 * u.TeV,
    ene_max=50 * u.TeV,
    energy_unit="TeV",
    num_ene=50,
    flux_unit="TeV cm-2 s-1",
)
```
