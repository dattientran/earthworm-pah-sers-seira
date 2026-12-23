from pathlib import Path

import numpy as np
import pandas as pd
from BaselineRemoval import BaselineRemoval
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks, peak_prominences, savgol_filter

DATA = Path(__file__).parent / "data"
PYR_SOILS = ["PYR1", "PYR2", "PYR3"]
ANTH_SOILS = ["ANTH1", "ANTH2", "ANTH3"]
SEIRA_GRID = np.arange(700, 3997, 2)
SERS_GRID = np.arange(400, 3201, 2)
SCALE = 0.977
SEED = 20261113


def read(name):
    table = pd.read_csv(DATA / name)
    return table.iloc[:, 0].to_numpy(), table.iloc[:, 1:]


def remove_spikes(y):
    # Whitaker-Hayes
    d2 = np.diff(y, n=2)
    d2 = np.r_[d2[0], d2, d2[-1]]
    deviation = d2 - np.median(d2)
    spikes = np.abs(0.6745 * deviation / np.median(np.abs(deviation))) > 7
    cleaned = y.copy()
    for i in np.flatnonzero(spikes):
        window = slice(max(i - 3, 0), i + 4)
        neighbors = y[window][~spikes[window]]
        if neighbors.size:
            cleaned[i] = neighbors.mean()
    return cleaned


def preprocess(x, y, grid, lam, spikes=False):
    y = np.interp(grid, x, y)
    if spikes:
        y = remove_spikes(y)
    y = savgol_filter(y, 5, 3)
    y = BaselineRemoval(y).ZhangFit(lambda_=lam, porder=1, repitition=15)
    return y - np.median([np.median(chunk) for chunk in np.array_split(y, 50)])


def load_seira(soil, days, lam):
    x, table = read(f"seira/{soil}.csv")
    return [preprocess(x, table[day].to_numpy(), SEIRA_GRID, lam) for day in days]


def load_sers(name):
    x, table = read(f"sers/{name}.csv")
    scans = [preprocess(x, table[scan].to_numpy(), SERS_GRID, 100, spikes=True) for scan in table]
    return np.mean(scans, axis=0)


def difference(soil, first):
    first, day20, day25 = load_seira(soil, [first, "Day 20", "Day 25"], 1000)
    return 1000 * ((day20 + day25) / 2 - first)


def modes(compound, intensity="IR intensity (km/mol)"):
    table = pd.read_csv(DATA / f"dft/{compound}.csv")
    return SCALE * table["Frequency (cm-1)"].to_numpy(), table[intensity].to_numpy()


def calculated_spectrum(grid, positions, intensities, width=10):
    half = width / 2
    return (intensities * half**2 / ((grid[:, None] - positions) ** 2 + half**2)).sum(axis=1)


def characteristic_peaks(grid, y):
    # CaPE
    y = y[grid <= 1800]
    scaled = (y - y.min()) / np.ptp(y)
    peaks, _ = find_peaks(scaled, prominence=0.03)
    prominence = peak_prominences(scaled, peaks)[0]
    peaks = np.sort(peaks[np.argsort(prominence)[::-1][:20]])
    return grid[peaks], y[peaks] / y[peaks].max()


def unique_peaks(product, parent):
    def bands(compound, threshold):
        positions, intensities = modes(compound)
        keep = (positions >= 700) & (positions <= 3700)
        positions, heights = positions[keep], intensities[keep] / intensities[keep].max()
        return positions[heights >= threshold], heights[heights >= threshold]

    positions, heights = bands(product, 0.05)
    parent_positions, _ = bands(parent, 0.10)
    keep = np.abs(positions[:, None] - parent_positions).min(axis=1) >= 15
    return positions[keep], heights[keep]


def capsim(spectra, grid, positions, heights, tolerance=16, cosine=False):
    # CaPSim
    pooled = maximum_filter1d(spectra, size=tolerance + 1, axis=-1, mode="nearest")
    values = pooled[:, np.abs(grid[:, None] - positions).argmin(axis=0)]
    scores = values @ heights
    if cosine:
        scores = scores / (np.linalg.norm(values, axis=1) * np.linalg.norm(heights))
    return scores


def shifted_control(positions, rng, n=1000):
    copies = np.empty((n, len(positions)))
    for copy in copies:
        for j, position in enumerate(positions):
            sides = [(max(position - 150, 700), position - 50),
                     (position + 50, min(position + 150, 3700))]
            sides = [side for side in sides if side[1] > side[0]]
            widths = np.array([high - low for low, high in sides])
            while True:
                low, high = sides[rng.choice(len(sides), p=widths / widths.sum())]
                copy[j] = rng.uniform(low, high)
                if np.abs(positions - copy[j]).min() >= 20:
                    break
    return copies


def band_height(x, y):
    def near(center):
        return y[np.abs(x - center) <= 6].mean()

    return 1000 * (near(1356) - np.interp(1356, [1290, 1430], [near(1290), near(1430)]))
