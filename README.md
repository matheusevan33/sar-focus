# SAR Focus

A small NumPy library for **complex synthetic aperture radar backprojection**. It maps range-compressed echoes to Cartesian image points and reports how much valid data supports each point. It is designed for teaching, algorithm comparisons and reproducible experiments with synthetic scenes.

[Guia em português](README.pt-BR.md) · [Reproducible point example](examples/point.py) · [Analytic tests](tests/test_analytic.py)

![Azimuth and ground-range power cuts through a simulated point at zero offset](examples/profiles.svg)

## Quick start

Use Python 3.10 or newer. From the repository root, create an environment, install the local package and run the example.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
python -m examples.point
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The library requires NumPy. The independent refraction test also needs SciPy. No sensor files or network calls are used by the examples.

The point example simulates 129 uniformly spaced antenna positions. The expected peak offset is (0.00, 0.00) m, with 129 contributing pulses and near-unit coherence. Run `python -m examples.profiles` to regenerate the plot above.

## Smallest useful example

The two pulses below return opposite phases. Their coherent sum cancels, while the incoherent power and valid pulse count stay positive.

```python
import numpy as np
from sar_focus import backproject

image = backproject(
    data=np.array([[0, 1], [0, -1]], dtype=complex),
    antenna_xyz=np.zeros((2, 3)),
    targets_xyz=[[1.0, 0.0, 0.0]],
    range_start_m=0.0,
    range_step_m=1.0,
    frequency_hz=1.25e9,
)
assert image["counts"][0] == 2
assert np.isclose(image["complex_mean"][0], 0)
assert np.isclose(image["incoherent_power"][0], 1)
```

## Data contract

| Argument | Shape or units | Meaning |
| --- | --- | --- |
| `data` | P × R, complex | One row per pulse, at least two range bins |
| `antenna_xyz` | P × 3, m | Finite Cartesian sensor positions |
| `targets_xyz` | N × 3, m | Reconstruction points in the same frame |
| `range_start_m`, `range_step_m` | m | One-way optical range of bin zero and positive bin spacing |
| `frequency_hz` | Hz | Positive carrier frequency |
| `sample_mode` | `linear` or `nearest` | Complex interpolation, linear by default |
| `phase_sign`, `pulse_phase` | ±1, P radians | Sign of propagation correction and an optional additive phase per pulse |
| `weights`, `groups` | P each | Nonnegative pulse weights and integer subaperture labels from 0 to 1023 |
| `surface_z`, `refractive_index` | m, dimensionless | Optional local surface height and constant index ≥ 1 |
| `chunk_pixels` | positive integer | Upper bound on points processed per block |

The default echo convention is exp(−j4πfR/c). The focusing step interpolates at the one-way optical range R and applies exp(+j4πfR/c) with the specified per-pulse phase. For a point below a flat interface, the solver finds the refracted path using a safeguarded Newton iteration. This mode needs an explicit surface height, scalar or one value per point, in a frame with a vertical z axis.

## Outputs and limits

- `complex_image` is the weighted complex sum. `complex_mean` divides by the sum of valid weights.
- `counts` and `weight_sum` report valid, positively weighted pulses. Out-of-range samples, nonfinite returns and invalid image points add no support.
- `incoherent_power` is the weighted mean of squared magnitudes. `coherence_factor` is the squared magnitude of the weighted sum divided by the product of total weight and weighted energy.
- With no support the means are NaN, the sum and coherence are zero. Inspect the counts to distinguish an unobserved point from phase cancellation.
- `subaperture_complex`, `subaperture_weight_sum`, `subaperture_incoherent_power_sum` and `subaperture_coherence_factor` are indexed by group and point. Missing group indices occupy zero rows. Use consecutive labels for large scenes.

Work grows with the product of pulses and image points. Block processing limits temporary arrays. Output memory also depends on the number of groups. The model assumes monostatic geometry, calibrated positions, uniformly sampled optical range and at most one flat refractive interface. Magnitude-only rasters lack the phase required for this calculation.

## Evidence and contributions

This standalone implementation grew out of an academic imaging project and was adapted with AI assistance. Its regression suite checks point response, sidelobes, complex linearity, phase cancellation, subapertures, interpolation, missing support and refraction against a separate scalar root solver. The supplied experiments use only simulated data. Performance on observed scenes and field accuracy remain unverified by this suite.

For a bug report, include the smallest synthetic case that illustrates the issue and the expected result. For changes to the numerical model, add an independent reference calculation and run the full suite. Please keep real acquisition data, credentials and geographic identifiers out of examples.

## License

[MIT](LICENSE).
