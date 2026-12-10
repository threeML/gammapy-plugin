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
    equal-contrib: true
    affiliation: 1
affiliations: 
 - name: University of Innsbruck
   index: 1

date:  10 December 2026
bibliography: paper.bib
---

# Summary
In astrophysics the usual goal is to find a physical model describing the system one is
observing. Data, taken by various instruments, allows to constrain the parameter space 
of one model or to discriminate between multiple models, determining which is closer to
the reality. While a model might be suitable to describe the source in one specific 
energy range it might fail to do so for emission seen in other parts.
Multiwavelength and -messenger observations therefore provide a powerful tool in finding
a model or parameter space that is as close to the reality as possible, ruling out any
options that fail to do so.

The here presented `gammapy-plugin` connects `gammapy`, a Python package for high level
gamma-ray astronomy [@gammapy], with `threeML`, a framework for joint statistical 
inference of multi-mission and -messenger data [@threeML]. This enables observations 
from imaging atmospheric Cherenkov telescopes to contribute to a joint analysis with 
other instruments, for which a `threeML` plugin exists. `gammapy` remains responsible for
handling the instrument's data, response functions, forward folding and the likelihood 
value calculation, while `threeML` takes care of the fitting or sampling.

# Statement of need
MWL analysis of astrophysical sources often rely on fitting flux points, as the data and
model need to be in the same domain for a joint fit. For calculating flux points a model
is needed or an ill-posed unfolding mechanism needs to be used. 
Those flux pints are then only valid for this specific model and the parameter set used
for calculating them. Subsequent fitting can therefore introduce model dependence and
will not preserve the full statistical information available in the original dataset.

Joint likelihood analysis offers an alternative: each dataset contributes a
likelihood evaluated for a shared source model. In gamma-ray astronomy, this
typically involves forward folding, in which predicted emission is transformed
into expected counts using the instrument response. This allows source
parameters to be constrained without first reducing each observation to a set
of independently estimated flux points.

The target users of `gammapy-plugin` are researchers who prepare gamma-ray
datasets with `gammapy` and wish to include them in `threeML` analyses. The package
provides the interface between `gammapy` datasets and the source models defined
with `astromodels` [@astromodels], which `threeML` uses for inference. Its purpose is
not to replace either framework, but to make their capabilities available in a
shared workflow. One scientific application is constraining high-energy emission
components using gamma-ray observations together with measurements at other
wavelengths.

# State of the field
Joint multiwavelength analysis in astrophysics plays a crucial role in constraining and
determining e.g. different emission mechanisms.
As different models can often reproduce similar observations, systematics from e.g. using
flux points produced for a different model, as little uncertainties as possible are 
required to determine the best fitting model.

In case of the current gammapy efforts the imposed constraints 
E.g. 


# Software design
The general software design follows the `threeML` approach of a plugin:
A model describing the region of interest gets passed to the plugin. The plugin then takes
care of folding that model through the relevant instrument responses and calculates the 
loglikelihood value for that realization.

In the case of `gammapy-plugin` those steps are fully performed by `gammapy` itself.
The main task of this plugin is to convert the `astromodels` [@astromodels] model into a
`gammapy` model and updating the parameters in the latter when they get changed during the
fitting process. A converter class taking care of this is provided with the plugin and
its `update` method gets called at each likelihood evaluation. The converter is desgined
in such a way, that the reverse updating (setting a value of a parameter in the converted
`gammapy` model) is direclty changing the value of the associated `astromodels` parameter.
This therefore allows for using `astromodels` for modelling and using `gammapy` for 
fitting as well instead of `threeML`.

Future work will also add a reverse converter, allowing to convert an `gammapy` model
into an `astromodels` model, for one enabling reuse of already existing `gammapy` models
in a `threeML` analysis and second using `gammapy`'s catalog functionalities to build an
`astromodels` model.

# Research impact statement

To ensure that the plugin does not alter the results, unit and integration tests against
the native `gammapy` results are performed and automatically run with continuous 
integration workflows.

The repository provides a worked spectral-analysis example using public
H.E.S.S. observations of the Crab Nebula. The example follows a `gammapy`
dataset-preparation workflow and performs Bayesian inference through `threeML`.
Together with the end-to-end spectral tests, this provides inspectable material
for evaluating the interface in a concrete astronomical analysis.

# AI usage disclosure

GitHub Copilot was used to assist with documentation, modifications and optimization to
existing code, and implementation of new features. OpenAI GPT-6.2 Sol, accessed through
OpenCode, was used to analyze and revise the language and structure of this
manuscript.

The authors of the code remain responsible for the accuracy, originality, licensing, and
ethical and legal compliance of the submitted materials. Changes to the main branch
of the repository require a pull request that is reviewed by a human member of the `threeML`
team before merging.

# Acknowledgements

# References
