"""Reconstruct a simulated point and inspect its azimuth and range profiles."""

import numpy as np

from sar_focus import backproject

C = 299_792_458.0


def focus_point():
    frequency, bandwidth = 1.25e9, 150e6
    start, step = 220.0, 0.05
    ranges = start + np.arange(1201) * step
    x = np.linspace(-25, 25, 129)
    sensors = np.column_stack([x, np.zeros_like(x), np.full_like(x, 150)])
    point = np.array([0.0, 200.0, 0.0])

    # Generate range-compressed samples independently from the imager.
    path = np.linalg.norm(sensors - point, axis=1)[:, None]
    response = np.sinc(2 * bandwidth * (ranges - path) / C)
    echoes = response * np.exp(-4j * np.pi * frequency * path / C)
    across = np.arange(-80, 81) * 0.05
    along = np.arange(-120, 121) * 0.05
    xx, yy = np.meshgrid(across, along)
    pixels = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]) + point
    result = backproject(echoes, sensors, pixels, start, step, frequency)
    power = np.abs(result["complex_image"].reshape(xx.shape)) ** 2
    relative_db = 10 * np.log10(np.maximum(power / power.max(), 1e-12))
    return across, along, relative_db, result


if __name__ == "__main__":
    x, y, db, image = focus_point()
    i, j = np.unravel_index(db.argmax(), db.shape)
    pixel = i * len(x) + j
    print(f"Synthetic peak offset in metres = ({x[j]:.2f}, {y[i]:.2f})")
    print(f"Contributing pulses = {image['counts'][pixel]}")
    print(f"Coherence = {image['coherence_factor'][pixel]:.8f}")
