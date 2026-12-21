# PHAETHON refactoring

## Stages 1–4 · Retrieval correctness and planet models

The public entry points remain `import heliosret as hr`, `hr.Retrieval` and `hr.load_posterior`. The new mapping assigns one model to each spectrum in insertion order. Supply two transit datasets with the same ordered bands and one covariance in ppm² per band.

```python
data = hr.MultiplanetTransit(inner_data, outer_data, covariance_ppm2)
fit = hr.Retrieval(models={"inner": atmosphere, "outer": hr.BareRock()}, data=data)
fit.add_uniform_prior("inner_T_iso", 400., 1600.)
fit.add_uniform_prior("outer_Rp_Rs", .01, .04)
fit.check()
```

Use a configured isothermal atmosphere with its other required parameters supplied. For an additional eclipse of the second planet, give that planet a thermal model, pass `data=[data, eclipse]` and set `eclipse_planet="outer"`. Only one planet supplies the eclipse. The covariance model currently covers two planets and assumes different wavelength channels are independent before baseline marginalization.

1. **Regression tests.** The tests exercise both orders of fixing and sampling conflicting parameters, finite data, asymmetric errors, group-name collisions, individual planet selection, rejected albedos and previously saved depth coordinates. A 10 ppm residual with a 2 ppm measurement error and 10 ppm jitter now gives χ² = 100/104 per band in either data path.
2. **Parameter resolution.** `parameters/resolution.py` reconciles model defaults, retrieval overrides and sampled coordinates. Choose only one of `a_Rs` and `T_eq0`, and only one of `log_chi` and `log_k_f`. Specifying `f_factor` replaces the heat engine. `parameters/priors.py` owns prior changes, and `parameters/composition.py` supplies the same abundance transforms for samples and posterior arrays.
3. **Observations.** `observations/bandpasses.py` projects spectra. `noise.py` applies offsets and jitter for a single point or a batch. `dataset.py` handles independent bands and `covariance.py` handles paired transits. `inference/likelihood.py` combines the eclipse and transit terms. For marginalized offsets, the reported χ² uses the conditional mean shifts. The normalized likelihood also accounts for integration over the offsets.
4. **Planet management.** `parameters/planetary.py` maps names to models, priors and local parameter names. `engines/multiplanet.py` collects predictions, preserving each climate's status. A request for one planet can run independently. Use `fit.calculate_model(theta, planet="outer")`, `fit.calculate_bond_albedo(theta, planet="inner")` or `post.calculate_draws(planet="inner")`. An albedo requires a thermal model. Corrected bands always use the paired data before selection.

Existing `model`, `companion` and `planet_names` arguments remain valid. The older constructor `JointTransit` retains the depth coordinate in ppm. The legacy adapter converts depth to radius ratio at evaluation time, preserving the original prior measure. A uniform radius ratio gives a different prior on depth.

## Stages 5–8 · Engines, diagnostics and compatibility

### 5. Separate model setup from atmospheric calculations

`models/` contains the shared planet interface, atmospheric and bare-rock configurations, and numerical defaults. `engines/atmosphere.py` coordinates a single prediction. It builds the inputs, requests the dayside and limb columns, then computes the requested spectra and band depths.

| Module | Responsibility |
| --- | --- |
| `engines/climate.py` | Gravity, heat redistribution, run options and warm-started RCE |
| `engines/profiles.py` | Prescribed dayside or limb temperatures and chemical profiles |
| `engines/emission.py` | Stellar scaling, emission and Bond albedo |
| `engines/transmission.py` | Limb scaling, aerosol sectors, the transmission pass and GPU cleanup on errors |
| `chemistry/` | FastChem inputs, elemental budgets, gas networks and mixture heat capacities |
| `engines/bare_rock.py` | Disk integration and geometric transits |
| `inference/execution.py` | Pilot tuning, production sampling, workers and optional validation |

Keep radiative transfer, atmospheric structure and the RCE solver in HELIOS-EOS. External transmission engines can still override `get_transmission_set`, `_set_up_transmission` and `calculate_transit_spectrum` on `heliosret.forward.Forward`. Keep target assumptions, observing scripts and the optional PLATON implementation outside the package.

### 6. Separate diagnostics from posterior storage

`Posterior` retains the sample arrays, archive interface and public methods. `diagnostics/quantities.py` computes gas fractions, partial pressures and molecular masses. `residuals.py` applies the fitted noise and conditional offsets. `predictions.py` stores spectra and profiles for each selected planet. `validation.py` checks the saved reference calculation before allocating a new forward engine. `inference/tuning.py` and `inference/reweighting.py` implement the numerical comparisons.

Use `post.calculate_draws(planet="outer")` to calculate only the outer atmosphere. Use `post.calculate_band_depths("transit", planet="outer")` to inspect its fitted depths. With correlated measurements the other planet still contributes to the conditional baseline.

### 7. Reuse calculations with the same inputs

- The two native transmission models may share a single HELIOS-EOS backend when they run sequentially, use prescribed temperatures, have no eclipse and match in stellar spectrum, opacity grids, species, scattering, GPU context and remaining solver settings. Each call supplies its own radius, gravity and orbit. The last owner releases the tables. Separate retrievals, workers, RCE calculations and external engines retain independent backends.
- Stellar grids are read-only inside engines. The public `read_star_flux` function still returns a writable array. Treat opacity directories as fixed for the lifetime of a retrieval. Close and rebuild after replacing an opacity table.
- Each worker thread retains up to two FastChem networks. Gas-phase runs restore the source abundances before applying metallicity and C/O. Prescribed molecules still reserve their atoms before solving the remaining gas. Ordinary condensation and rainout calculations start with a fresh solver.
- Single-process geometric or tabulated bare-rock likelihoods use bounded batches. The same observation model handles one sample or a batch. Out-of-range samples fall back to direct integration. Stored spectra and the validation reference use direct quadrature.

### 8. Verify the public interface

The original modules for data, composition, engine classes, planetary parameters, chemistry, tuning and reweighting remain importable. `heliosret.models` and `heliosret.parameters` now expose their classes and functions from packages. Scripts using public imports can continue to use them. Scripts that open Python source files by path need the new locations.

Run `python -m unittest discover -s tests` in the distribution checkout. The portable tests use synthetic grids. FastChem integration tests run when the external data and solver are available. Checks cover module imports, table invalidation, alternative parameters, covariance, one-planet selection, batch versus scalar likelihoods, legacy descriptions and checkpoint reloads.

The refactor was also checked with independent atmospheric spectra, a dense Gaussian likelihood for 105 paired channels, a two-atmosphere pilot and validation, and a separate RCE fit with warm starts, cached validation and a two-worker sampling check. These short runs test the software paths. Their sample counts are unsuitable for inference.
