"""Complex SAR backprojection with explicit physical units and observable support.

Inputs are complex, range-compressed samples. Range is the one-way optical
path in metres. The default echo convention is exp(-j4piR/lambda).
"""
from __future__ import annotations
import numpy as np

C0 = 299792458.0


def optical_path(horizontal, air_height, depth, refractive_index):
    """One-way length for air and a flat, homogeneous second medium.

    Use safeguarded Newton iterations to locate the crossing point on the
    interface. The unknown is the horizontal distance in the second medium.
    """
    h, a, d = np.broadcast_arrays(np.asarray(horizontal, dtype=float),
                                 np.asarray(air_height, dtype=float),
                                 np.asarray(depth, dtype=float))
    n = float(refractive_index)
    length = np.hypot(h, a + d)
    if n == 1:
        return length
    valid = (d > 0) & (a > 0) & np.isfinite(h)
    length = np.where((d > 0) & (a <= 0), np.nan, length)
    length = np.where(valid & (h == 0), a + n * d, length)
    solve = valid & (h > 0)
    if not np.any(solve):
        return length
    h, a, d = h[solve], a[solve], d[solve]
    sine = h / np.hypot(h, a)
    x = np.minimum(h, d * sine / np.sqrt(np.maximum(n*n - sine*sine, 1e-16)))
    lower, upper = np.zeros_like(x), h.copy()
    for _ in range(24):
        air, medium = np.hypot(a, h - x), np.hypot(d, x)
        residual = n*x/medium - (h-x)/air
        done = np.abs(residual) < 1e-13
        if np.all(done):
            break
        upper = np.where(residual > 0, x, upper)
        lower = np.where(residual <= 0, x, lower)
        derivative = n*d*d/(medium**3) + a*a/(air**3)
        trial = x - residual / derivative
        step = np.where((trial > lower) & (trial < upper), trial, 0.5*(lower+upper))
        x = np.where(done, x, step)
    length[solve] = np.hypot(a, h-x) + n*np.hypot(d, x)
    return length


def _accumulate(data, antenna, targets, surfaces, origin, increment, k,
                mode, weights, phase, groups, ngroups, refractive_index):
    """Process a block of image points. Axis 0 is point, axis 1 is pulse."""
    valid_target = np.isfinite(targets).all(axis=1)
    clean = np.where(valid_target[:, None], targets, 0.0)
    dx = antenna[:, 0] - clean[:, 0, None]
    dy = antenna[:, 1] - clean[:, 1, None]
    dz = antenna[:, 2] - clean[:, 2, None]
    distance = np.sqrt(dx*dx + dy*dy + dz*dz)
    if refractive_index != 1:
        below = valid_target & (clean[:, 2] < surfaces)
        z = surfaces[below, None]
        distance[below] = optical_path(
            np.hypot(dx[below], dy[below]), antenna[:, 2] - z,
            z - clean[below, 2, None], refractive_index,
        )

    location = (distance - origin) / increment
    last = data.shape[1] - 1
    valid = (valid_target[:, None] & (weights > 0) & np.isfinite(location)
             & (location >= 0) & (location <= last))
    # Select a safe dummy bin for masked pairs. Its value never contributes.
    q = np.where(valid, location, 0.0)
    row = np.arange(len(antenna))
    if mode == 0:
        sample = data[row, np.floor(q + 0.5).astype(np.intp)]
    else:
        low = np.floor(q).astype(np.intp)
        fraction = q - low
        # Exact hits must not read a nonfinite, unused neighbor.
        high = low + (fraction > 0)
        with np.errstate(invalid="ignore"):
            sample = data[row, low]*(1-fraction) + data[row, high]*fraction

    valid &= np.isfinite(sample)
    sample = np.where(valid, sample, 0.0j).astype(np.complex128, copy=False)
    weight = np.where(valid, weights, 0.0)
    angle = k * np.where(valid, distance, 0.0) + phase
    focused = weight * sample * np.exp(1j * angle)
    power = weight * np.abs(sample)**2
    total = focused.sum(axis=1)
    energy = power.sum(axis=1)
    support = weight.sum(axis=1)
    count = valid.sum(axis=1, dtype=np.int64)

    if ngroups == 1:
        return (total, energy, support, count, total[None, :],
                energy[None, :], support[None, :])
    subs = np.zeros((ngroups, len(targets)), dtype=complex)
    subenergy = np.zeros(subs.shape, dtype=float)
    subweight = np.zeros(subs.shape, dtype=float)
    for group in np.unique(groups):
        select = groups == group
        subs[group] = focused[:, select].sum(axis=1)
        subenergy[group] = power[:, select].sum(axis=1)
        subweight[group] = weight[:, select].sum(axis=1)
    return total, energy, support, count, subs, subenergy, subweight


def backproject(data, antenna_xyz, targets_xyz, range_start_m, range_step_m, frequency_hz,
                *, sample_mode='linear', phase_sign=1, weights=None, pulse_phase=None,
                groups=None, surface_z=None, refractive_index=1.0, chunk_pixels=256):
    """Return complex sums and independently interpretable coherence/support maps.

    pulse_phase: radians, multiplied into the sample as exp(+1j*pulse_phase).
    Subsurface calls require a local Cartesian frame with vertical z (e.g. ENU).
    surface_z is scalar or per-target. Above-surface targets use free space.
    Invalid samples/out-of-range contributions are omitted, never wrapped/clamped.
    """
    data = np.asarray(data)
    antenna = np.asarray(antenna_xyz, dtype=np.float64)
    targets = np.asarray(targets_xyz, dtype=np.float64)
    if data.ndim != 2 or not np.iscomplexobj(data):
        raise ValueError('data must be a complex matrix with shape (pulses, range)')
    if data.shape[0] < 1 or data.shape[1] < 2 or antenna.shape != (data.shape[0], 3):
        raise ValueError('range samples and per-pulse navigation dimensions must agree')
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError('targets must have shape(N,3)')
    if not np.isfinite(antenna).all():
        raise ValueError('antenna_xyz contains missing or nonfinite navigation')
    if not np.isfinite([range_start_m, range_step_m, frequency_hz, refractive_index]).all() or range_step_m <= 0 or frequency_hz <= 0 or refractive_index < 1:
        raise ValueError('invalid physical range/frequency/refractive parameters')
    if isinstance(chunk_pixels, (bool, np.bool_)) or not isinstance(chunk_pixels, (int, np.integer)):
        raise ValueError('chunk_pixels must be a positive integer')
    if sample_mode not in ('nearest', 'linear') or phase_sign not in (-1, 1) or chunk_pixels < 1:
        raise ValueError('invalid interpolation, phase convention or chunk size')
    npulses, nt = len(data), len(targets)
    w = np.ones(npulses) if weights is None else np.asarray(weights, dtype=np.float64)
    phase = np.zeros(npulses) if pulse_phase is None else np.asarray(pulse_phase, dtype=np.float64)
    g = np.zeros(npulses, np.int64) if groups is None else np.asarray(groups)
    if w.shape != (npulses,) or phase.shape != (npulses,) or g.shape != (npulses,):
        raise ValueError('weights, phases and groups require one value per pulse')
    if not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(phase).all():
        raise ValueError('weights must be finite/nonnegative and phase must be finite')
    if not np.issubdtype(g.dtype, np.integer) or (g < 0).any():
        raise ValueError('groups must be nonnegative integers')
    if np.any(g > 1023):
        raise ValueError('group indices must be in the range 0 through 1023')
    g = g.astype(np.int64)
    ngroups = int(g.max())+1 if len(g) else 1
    if surface_z is None:
        if refractive_index != 1: raise ValueError('subsurface refraction requires explicit surface_z in a local vertical frame')
        surface = np.zeros(nt)
    else:
        surface = np.broadcast_to(np.asarray(surface_z, np.float64), (nt,)).copy()
        if not np.isfinite(surface).all(): raise ValueError('surface_z must be finite')
    sums = np.zeros(nt, np.complex128); energy = np.zeros(nt); weightsum = np.zeros(nt); counts = np.zeros(nt, np.int64)
    subs = np.zeros((ngroups, nt), np.complex128); subenergy = np.zeros((ngroups, nt)); subweight = np.zeros((ngroups, nt))
    # Bound the number of pulse/point pairs in each temporary matrix.
    chunk_pixels = min(chunk_pixels, max(1, 262144 // npulses))
    for start in range(0, nt, chunk_pixels):
        sl = slice(start, min(start+chunk_pixels, nt))
        result = _accumulate(data, antenna, targets[sl], surface[sl], float(range_start_m), float(range_step_m),
                             phase_sign*4*np.pi*frequency_hz/C0, int(sample_mode=='linear'), w, phase, g, ngroups, float(refractive_index))
        sums[sl], energy[sl], weightsum[sl], counts[sl] = result[:4]
        subs[:, sl], subenergy[:, sl], subweight[:, sl] = result[4:]
    coherent = np.divide(sums, weightsum, out=np.full(nt, np.nan+1j*np.nan), where=weightsum>0)
    power = np.divide(energy, weightsum, out=np.full(nt, np.nan), where=weightsum>0)
    cf = np.divide(np.abs(sums)**2, weightsum*energy, out=np.zeros(nt), where=(weightsum*energy)>0)
    subcf = np.divide(np.abs(subs)**2, subweight*subenergy, out=np.zeros_like(subweight), where=(subweight*subenergy)>0)
    return {'complex_image': sums, 'complex_mean': coherent, 'coherence_factor': np.clip(cf, 0, 1),
            'incoherent_power': power, 'weight_sum': weightsum, 'counts': counts,
            'subaperture_complex': subs, 'subaperture_weight_sum': subweight,
            'subaperture_coherence_factor': np.clip(subcf, 0, 1),
            'subaperture_incoherent_power_sum': subenergy}
