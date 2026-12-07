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
HAWC and H.E.S.S.

<div class="alert alert-block alert-warning">
<b>WARNING:</b> We need to use `pandas<3.0.0` in the following to work with the HAWC public data.
</div>

We are using the HAWC accelerated likelihood plugin (HAL) for 3ML in the following for HAWC data and the gammapy-plugin for the H.E.S.S. data.

For the HAWC data we follow the [HAL Example](https://threeml.readthedocs.io/en/stable/notebooks/hal_example.html) from the threeML documentation.


## Setup HAWC Data

First we are gonna download the public data.
```python
%matplotlib inline

import requests
import shutil
import os


def get_hawc_file(filename, odir="./", overwrite=False):

    if overwrite or not os.path.exists(odir + filename):
        url = "https://data.hawc-observatory.org/datasets/crab_data/public_data/crab_2017/"

        req = requests.get(url + filename, verify=False, stream=True)
        req.raw.decode_content = True
        with open(odir + filename, "wb") as f:
            shutil.copyfileobj(req.raw, f)

    return odir + filename


maptree = "HAWC_9bin_507days_crab_data.hd5"
response = "HAWC_9bin_507days_crab_response.hd5"
odir = "./"
```

Let's read it in

```python
maptree = get_hawc_file(maptree, odir)
response = get_hawc_file(response, odir)

assert os.path.exists(maptree)
assert os.path.exists(response)
```


```python
from hawc_hal import HAL, HealpixConeROI
import matplotlib.pyplot as plt
from threeML import *

# Define the ROI.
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

Use the gammapy workflow to create a spectrum dataset

```python
import astropy.units as u
import matplotlib.pyplot as plt
from astromodels.core.model import Model
from astromodels.functions import Log_parabola, Log_uniform_prior, Uniform_prior
from astromodels.sources import PointSource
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
```

```python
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


```python
logp = Log_parabola()
ps = PointSource(
    source_name="crab",
    ra=target_position.ra.deg,
    dec=target_position.dec.deg,
    spectral_shape=logp,
)
logp.K.prior = Log_uniform_prior(lower_bound=1e-22, upper_bound=1e-18)  # this is in keV
logp.K = 1e-11 * u.Unit("TeV-1 cm-2 s-1")
logp.piv = 7 * u.TeV
logp.piv.free = False
logp.alpha.prior = Uniform_prior(lower_bound=-5, upper_bound=5)
logp.alpha = -2
logp.beta.prior = Uniform_prior(lower_bound=-2, upper_bound=2)
logp.beta = 0.1

model = Model(ps)
```

Nice :)
We now initialize an `BayesianAnalysis` that links the model to the data and handles
the sampling.
We use `emcee` as a sampler which is always installed when installing `3ML`.

```python
ba = BayesianAnalysis(model, DataList(gl, hawc))
ba.set_sampler("emcee")
ba.sampler.setup(n_iterations=400, n_burn_in=100)
ba.sample()
res = ba.results
res
```
```python
res.corner_plot()
```

```python
display_spectrum_model_counts(ba)
```

```python
hawc.display_stacked_image()
```

```python
plot_spectra(
    res,
    ene_min=1 * u.TeV,
    ene_max=100 * u.TeV,
    energy_unit="TeV",
    num_ene=50,
    flux_unit="TeV m-2 s-1",
)
```

```python

```
