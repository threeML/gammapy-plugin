---
title: 'gammapy-plugin: Integrating gammapy datasets into threeML for joint astrophysical inference'
tags:
  - python
  - astronomy
  - astrophysics
  - high-energy
  - iact
authors:
  - name: Tobias Preis
    orcid: 0009-0001-7110-6764
    affiliation: 1
  - name: J. Michael Burgess
    orcid: 0000-0003-3345-9515
    affiliation: 2
  - name: Sajan Kumar
    orcid: 0000-0002-5167-1221
    affiliation: 3
affiliations: 
  - name: University of Innsbruck, Department of Astrophysics and Particle Physics, Technikerstraße 25, 6020 Innsbruck, Austria
    index: 1
  - name: Independent Researcher, Germany
    index: 2
  - name: Department of Physics and Astronomy, University of Maryland, College Park, Maryland 20742, USA
    index: 3

date:  10 December 2026
bibliography: paper.bib
---

# Summary
A model that explains an astronomical source at one wavelength may fail at another.
Combining observations from different instruments helps astrophysicists distinguish
between competing explanations for the source's emission.

`gammapy-plugin` connects `gammapy`, a Python package for gamma-ray astronomy
[@gammapy], to `threeML`, a framework for joint statistical analysis [@threeML].
Researchers can use it to analyze observations from imaging atmospheric Cherenkov
telescopes (IACTs) alongside data from other instruments, each handled by its own `threeML` plugin.
Each plugin wraps an instrument's official analysis tool and its instrument-specific
response, and `threeML` combines the resulting likelihoods to constrain a shared
source model.

# Statement of need
Whether the parameters are fitted or sampled, the likelihood for each dataset must
compare model predictions and measurements in the same space, either the physical photon
space of the model or the counts space of the instrument. One option is to
estimate flux points from the observations and compare them with the model in
photon space. Flux points typically assume a reference spectral shape within
each energy bin and may retain less information than the
original counts-space likelihood. For count data, forward folding instead brings
the model into counts space: the photon spectrum is folded through the
instrument response to predict counts, which are compared directly with the
observations. It also avoids the third option, unfolding, which requires
inverting a generally non-invertible response.
`gammapy-plugin` enables forward-folded likelihoods of `gammapy` datasets within 
`threeML`.

The target users of `gammapy-plugin` are researchers who prepare gamma-ray
datasets with `gammapy` and wish to include them in `threeML` analyses. The package
provides the interface between `gammapy` datasets and the source models defined
with `astromodels` [@astromodels], which `threeML` uses for inference. Its purpose is
not to replace either framework, but to make their capabilities available in a
shared workflow. One scientific application is constraining high-energy emission
components using gamma-ray observations together with measurements at other
wavelengths. For example, in pulsar wind nebulae the combined measurements can
determine the contributions from synchrotron and inverse Compton emission and help
constrain the nebular magnetic field.

# State of the field
`gammapy-mwl`[^1] extends the range of
observations that can be analyzed jointly within `gammapy`. In this approach,
each observation must be represented by a `gammapy` dataset, with instrument-response
evaluation and likelihood calculations implemented through that dataset interface.
Supporting an instrument whose response or data representation does not map readily
onto the existing structures can therefore require substantial adaptation or be limited
to approximations.

`threeML` places the common interface at the likelihood level [@threeML]. Each
plugin can retain its own data representation and response calculations while
evaluating a likelihood contribution for a shared source model. Examples include
`BALROG` [@balrog] for Fermi/GBM, which is used to localize gamma-ray bursts and
recalculates the response of the non-imaging instrument for every new sky position
during sampling, and `PySPI` [@pyspi] for INTEGRAL/SPI.
The COSI mission's high-level analysis software, `cosipy` [@cosipy],
similarly integrates with `threeML`
for joint analyses. `gammapy-plugin` brings `gammapy` datasets into this
ecosystem, so their likelihood contributions can be combined with those from other
plugins without porting those instruments' response calculations into `gammapy`.
Extending the dataset support in `gammapy-mwl` would broaden what can be analyzed
within `gammapy`; a `threeML` plugin instead makes the likelihoods for existing
`gammapy` datasets available alongside those of other backends.

# Software design
The design separates source-model translation from instrument-response evaluation
and statistical calculations. At each likelihood evaluation, `threeML` supplies
the current parameters of the shared source model. The plugin synchronizes the
corresponding `gammapy` model parameters and delegates forward folding and
fit-statistic calculation to `gammapy`, returning the resulting log-likelihood
contribution to `threeML`.

Reusing `gammapy`'s dataset machinery avoids maintaining a second implementation
of its response evaluation and statistics. The trade-off is that the interface
depends on compatible dataset and model representations and must preserve
parameter values, units, and conventions across the two frameworks. Model
translation and parameter synchronization, rather than a new response or
inference algorithm, are therefore the central responsibilities of the package.

A converter exposes `astromodels` source models through `gammapy`'s model interfaces. 
Linked parameters also propagate changes
made in the converted `gammapy` model back to the corresponding `astromodels` 
parameters, including conversion between compatible units. This permits an `astromodels`
model to be fitted with `gammapy` as well as used in a `threeML` analysis.

This two-way parameter linkage is distinct from converting an arbitrary native
`gammapy` model into an `astromodels` model. Such a reverse converter remains
future work and would enable reuse of existing `gammapy` models and
catalog-based model construction in `threeML`.

# Research impact statement
The repository includes a worked notebook that demonstrates a joint Bayesian fit
to public observations of the Crab Nebula by HAWC[^2] [@Abeysekara2017] and by
H.E.S.S., from its First Public Data Release [@hess-dl3dr1]. The HAWC Accelerated Likelihood
plugin (`HAL`) [@hal] evaluates the HAWC likelihood, and `gammapy` evaluates the 
H.E.S.S. likelihood through `gammapy-plugin`. `threeML` combines the two likelihoods to
fit a shared spectral model.

Validation combines unit tests of the interface with end-to-end spectral tests.
For the Crab Nebula, the power-law index fitted with a converted `astromodels`
model agrees with that of a native `gammapy` model to within 0.1%. Bayesian
spectral tests for the Crab Nebula and PKS 2155-304 recover the reference
power-law indices of $2.63 \pm 0.07$ and $3.46 \pm 0.25$, as well as the
normalizations, within the $1\sigma$ uncertainties reported by @gammapy-val,
which validated `gammapy` analyses of the same data against established IACT
analysis tools.

# AI usage disclosure
GitHub Copilot was used to assist with documentation, modification and optimization of
existing code, and implementation of new features. OpenAI GPT-6.2 Sol, accessed through
OpenCode, was used to analyze and revise the language and structure of this
manuscript, as was Claude Opus 5.5 (Anthropic), accessed through Claude Code.

The authors remain responsible for the accuracy, originality, licensing, and
ethical and legal compliance of the submitted materials. Changes to the main branch
of the repository require a pull request that is reviewed by a human member of the
`threeML` team before merging.

# Acknowledgements
We are grateful to Anjana Talluri for contributions in the early stages of the
project, and to Nicola Omodei and Niccolò Di Lalla for insightful conversations
during development.

# References

[^1]: [https://github.com/gammapy/gammapy-mwl](https://github.com/gammapy/gammapy-mwl)
[^2]: [https://data.hawc-observatory.org/datasets/crab_data/index.php](https://data.hawc-observatory.org/datasets/crab_data/index.php)
