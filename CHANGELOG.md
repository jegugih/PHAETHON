# PHAETHON changelog

## Unreleased

### Package layout and imports

- **Breaking change.** The forwarding modules and `JointTransit` have been removed. Use `import heliosret as hr` for the nine public names and the [import guide](PHAETHON_refactoring.md#updating-imports) for helpers.
- For engine-specific properties of a multiplanet fit, select `fit.forward.primary` or `fit.forward.companion` explicitly.
- Model setup and the forward engines now share physical constants and redistribution defaults. Only temperature-dependent heat capacities load the table.
- `io/` now handles stellar files, saved retrieval descriptions and posterior archives. The model settings and heat-capacity table ship with their respective modules. Older posteriors keep their original parameter names and priors on reload.

### Bare-surface emission and atmospheric transmission

- Fit the shortwave surface albedo (`A_sw`), the wavelength where it drops to zero (`sw_cutoff_um`) and thermal beaming (`f_beam`) together in `BareRock`. The surface is grey if the cutoff has no value or prior.
- Each cutoff sets the absorbed starlight, thermal cooling and emitted spectrum. The solver checks the temperature change in every ring and bypasses band tables built for a different cutoff.
- `Atmosphere` also uses `A_sw` and accepts a fixed `sw_cutoff_um`. Existing `A_s` and `albedo_cutoff_um` inputs still work. Keep the original prior names when resuming a run.
- The README shows a bare-surface eclipse fit and a five-parameter transmission fit with HELIOS-EOS and FastChem.

### Engines, posterior predictions and performance

- PHAETHON now separates model setup, chemistry, climate, temperature profiles, spectra and diagnostics.
- Compatible prescribed transit models in one retrieval can share a HELIOS-EOS opacity cache. Each planet supplies its own geometry and atmosphere. RCE runs, eclipse models and external engines keep their own backends.
- Gas-phase FastChem calculations reuse initialization within a worker. The elemental inventory resets for each sample. Input changes invalidate cached tables.
- Single-process bare-rock fits evaluate geometric transits and tabulated emission in batches. Direct quadrature remains the default for emission and the fallback outside the chosen table.
- Configuration errors such as a bad grid or an unknown species now reach the caller. Invalid sampled temperatures and numerical model failures are rejected. Validation and named posterior predictions reuse compatible saved results.

### Retrieval correctness and multiplanet fits

- Fit two planets in matching transit bands with a covariance in ppm² per band. Use `Retrieval(models={"b": b, "c": c}, data=data)`. Either planet can have an atmosphere or a bare surface. Use `eclipse_planet` to choose which one supplies an optional eclipse.
- A sampled orbital or redistribution parameter can no longer be hidden by an explicitly fixed alternative. Conflicts now fail before sampling. Model defaults can still be replaced.
- Depths must be finite and both error bars must be positive and finite. A group sharing its data kind's name now counts its jitter once. Reported χ² includes jitter in single-planet and multiplanet fits. Refit affected jitter collisions or conflicting priors. A change in reported χ² alone does not require resampling.
- Named predictions and Bond albedos use the selected planet. A rejected prediction returns no albedo. Observation terms are available through `calculate_loglike_terms`.
- Use `MultiplanetTransit` with two planet models. A `BareRock` gives a geometric transit. Archived companion depths in ppm retain their original prior.
