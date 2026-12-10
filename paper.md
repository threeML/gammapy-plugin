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
other instruments, for which a `threeML` plugin exists.`gammapy` remains responsible for
handling the instrument's data, response functions, forward folding and the likelihood 
value calculation, while `threeML` takes care of the fitting or sampling.

# Statement of need
Often MWL analysis of astrophysical sources rely on fitting flux points. For calculating
flux points a model is needed (often something like a Powerlaw or Logparabola). They are 
then only valid for this specific model and using them to infer data on a different model
is intrinsically wrong, leading to unquantified uncertainties.
While there are current efforts in the gammapy community to allow for MWL analysis their
efforts are based on providing the data of all the different instrument in one common
data format.
3ML tries to solve this problem differently, while it also supports common data formats
like OGIP:
The approach is a plugin based framework, where each instrument has its own plugin, which 
acts as an interface to the official instrument software.
The plugin gets handed a model with the sole task of evaluating it using the official software
and return a loglikelihood value which 3ML then uses for fitting or sampling.
This approach allows to fully exploit an instrument's capabilities without being restricted
by constraints imposed by a common data format.
The latter is getting more relevant with e.g. polarization data or different messengers
like neutrinos.

Including data from IACT instruments like e.g. H.E.S.S., MAGIC, Veritas or the upcoming
CTAO in 3ML allows to directly fit and sample physical models e.g. constraining thehigh-energy
inverse compton component using a forward folding approach.

# State of the field
Joint multiwavelength analysis in astrophysics plays a crucial role in constraining and
determining e.g. different emission mechanisms.
As different models can often reproduce similar observations, systematics from e.g. using
flux points produced for a different model, as little uncertainties as possible are 
required to determine the best fitting model.

In case of the current gammapy efforts the imposed constraints 
E.g. 


# Software design
The general software design follows the 3ML approach of a plugin:
A model describing the region of interest gets passed to the plugin which then takes
care of folding the model through the relevant instrument responses and calculates the 
loglikelihood value for that realization.

In the case of the gammapy-plugin those steps are fully performed by gammapy itself.
The main task of this plugin is to convert the astromodels' [@astromodel] model into a gammapy model
and updating the parameters in the latter when they get changed during the fitting process.
A converter class taking care of this is provided with the plugin and its `update` method
gets called at each likelihood evaluation.

Future versions will also allow for a reverse model converter as well as updating the 
astromodel's parameters by setting the corresponding gammapy parameters.
This will allow for modelling using astromodels


# Research impact statement

To ensure that the plugin does not alter the results, unit and integration tests against
the native `gammapy` results are performed and automatically run with continuous 
integration workflows.

The repository provides a worked spectral-analysis example using public
H.E.S.S. observations of the Crab Nebula. The example follows a Gammapy
dataset-preparation workflow and performs Bayesian inference through threeML.
Together with the end-to-end spectral tests, this provides inspectable material
for evaluating the interface in a concrete astronomical analysis.

# AI usage disclosure

GitHub Copilot was used to assist with documentation, modifications and optimization to
existing code, and implementation of new features. OpenAI GPT-6.2 Sol, accessed through
OpenCode, was used to analyze and revise the language and structure of this
manuscript.

The authors of the code remain responsible for the accuracy, originality, licensing, and
ethical and legal compliance of the submitted materials. Changes to the main branch
of the repository require a pull request that is reviewed by a human member of the threeML
team before merging.

# Acknowledgements

# References
