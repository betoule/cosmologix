# Release history

### Unreleased
- Add Union3_1_UNITY17, the single-population UNITY 1.7 reanalysis of Union 3.1 (arXiv:2601.19424), as an alternative to Union3_1 (UNITY 1.8, two populations). Both share the same spline-node redshift grid.

### v1.2.0
- Add the DES-Dovekie reanalysis of the DES 5-year supernova sample (arXiv:2511.07517) to the set of available likelihoods

### v1.1.0
- Add Union3.1 (UNITY 1.8 reanalysis of Union3, arXiv:2601.19424) to the set of available likelihoods
- Fix JAX recompiling the likelihood twice at the start of a fit: the flattened start point is now strongly typed, so the jitted likelihood/Jacobian is compiled only once. Fits are roughly 2x faster with unchanged results.

### v1.0.1
- Bug fix release
  - Fix CLI issues introduced by recent typer changes
  - JOSS paper and reference updates

### v1.0.0
- Update DESI DR2 likelihood
- Provide a mechanism to transform axes in the low-level API of display.plot_contours
- Automatically compute derived parameters and uncertainties in the output of fitter.fit
- Handle edge case of frequentist contour exploration with zero free parameters
- Enable selection of "uncalibrated" BAO priors from the CLI by appending `*` to the prior name

### v0.9.9
- API refinement: Introduction of parameters.get_priors to ease retrieval of predifined priors by name
- Introduction of the helper parameters.get_constrained_params, making it easy to decide which parameters are constrained by a given set of probes.
- Get rid of annoying XLA warnings
- Use tagged versions for DES files (fixing download issues)
- Update documentation and examples
- Drop support for python 3.10

### v0.9.8
- API refinement:
  - introduction of `parameters.get_cosmo_params`
  - deprecation of `parameters.lcdm_deviation`
- Improved docstrings
- Improved documentation
- Clarify the scaling of the DETF FoM
- Enable storing files in ASDF format
- Shorten the paper
- Minor bug Fixes

### v0.9.7
- Improved documention
- Refined API to simplify providing distance measurements

### v0.9.6
- 1D profile likelihoods
- Group exploration results in a single file
- Improve handling of labels in corner plots
- Change name of `Omega_m` to `Omega_bc` to lift possible confusion on neutrinos contribution accounting
- Provide high level interface compatible with the command line interface
- Limit cache size inflation

## v0.9.5
- Add DESI DR2 BAO measurements (rename DESI2024 to DESIDR1 for consistency)
- Add a Planck prior consistent with what is used in DESI DR2 (named PR4)
- Various bug fixes related to jax version
- Add minimal support for corner plots

## v0.9.4
- Add SH0ES to the list of available priors
- Compute the dark energy task force Figure of Merit (FoM) from the Fisher matrix for dark energy models
- Report χ² and fit probability in addition to best-fit parameters
- Improve the estimate of contour exploration time

## v0.9.3
- Implement a cache mechanism to mitigate pre-computation delays
- Extend the set of cosmological computation available, by adding comoving volume and lookback time
- Improvements to the command line interfacements (ability to change contour thresholds)
- Add Union3 to the set of available likelihoods

## v0.9.2
- Rewrite some of the core function to improve speed of contour exploration by about 10x
- Enable exploration of curved cosmologies (solving nan issue around Omega_k = 0)

## v0.9.1
- Add a command line interface. Makes it easy to compute bestfits, and 2D Bayesian contours for a given set of constraints
- Auto-detect under-constrained parameters

## v0.9.0
- First release with complete feature set
- Accuracy tested against CAMB and CCL
- Build-in fitter and frequentist contour exploration, taking advantage of auto-diff

## v0.1.0
- Initial release
- Core distance computation available
