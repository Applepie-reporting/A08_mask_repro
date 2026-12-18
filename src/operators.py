"""Centroid-registered, rotationally symmetric forward and restoration operators."""
import numpy as np
from scipy import fft
from scipy.ndimage import rotate
from scipy.signal import fftconvolve


class RadialPSF:
    def __init__(self, data, calibration):
        use = data["original"].copy()
        if not calibration:
            use = ~use
            use[np.argmin(data["image_radius_mm"])] = True
            use[np.argmax(data["image_radius_mm"])] = True
        radii = data["image_radius_mm"][use]
        order = np.argsort(radii)
        self.radii = radii[order]
        self.kernels = data["kernels"][use][order]
        self.pitch = data["pitch_um"].item() / 1000

    def kernel(self, y, x):
        radius = min(np.hypot(y, x) * self.pitch, self.radii[-1])
        hi = np.searchsorted(self.radii, radius, side="right").clip(1, len(self.radii) - 1)
        weight = (radius - self.radii[hi - 1]) / (self.radii[hi] - self.radii[hi - 1])
        canonical = (1 - weight) * self.kernels[hi - 1] + weight * self.kernels[hi]
        angle = np.degrees(np.arctan2(x, y))
        result = rotate(canonical, angle, reshape=False, order=1, prefilter=False)
        return (result / result.sum()).astype(np.float32)


def forward(image, model, stride=224):
    """Source-weighted, mass-preserving piecewise convolution with triangular weights."""
    output = np.zeros_like(image)
    n = image.shape[0]
    center = (n - 1) / 2
    for y in range(0, n + stride - 1, stride):
        for x in range(0, n + stride - 1, stride):
            kernel = model.kernel(y - center, x - center)
            r = kernel.shape[0] // 2
            y0, y1 = max(0, y - stride + 1), min(n, y + stride)
            x0, x1 = max(0, x - stride + 1), min(n, x + stride)
            wy = (1 - np.abs(np.arange(y0, y1, dtype=np.float32) - y) / stride)
            wx = (1 - np.abs(np.arange(x0, x1, dtype=np.float32) - x) / stride)
            source = image[y0:y1, x0:x1] * wy[:, None] * wx
            patch = fftconvolve(source, kernel)
            yl, yh = max(0, y0 - r), min(n, y1 + r)
            xl, xh = max(0, x0 - r), min(n, x1 + r)
            output[yl:yh, xl:xh] += patch[yl-y0+r:yh-y0+r, xl-x0+r:xh-x0+r]
    return output


def transfer(kernel, n):
    spatial = np.zeros((n, n), np.float32)
    side = kernel.shape[0]
    spatial[:side, :side] = kernel
    spatial = np.roll(spatial, -(side // 2), axis=(0, 1))
    return fft.rfft2(spatial)


def inverse(otf, alpha, method):
    strength = np.abs(otf) ** 2
    if method == "cls":
        y = fft.fftfreq(otf.shape[0])[:, None]
        x = fft.rfftfreq(otf.shape[0])
        lap = 4 - 2 * np.cos(2 * np.pi * y) - 2 * np.cos(2 * np.pi * x)
        penalty = alpha * (0.1 + lap ** 2)
    else:
        penalty = alpha
    gain = otf.conj() / (strength + penalty)
    gain[0, 0] = 1  # Preserve constant detector-plane irradiance.
    return gain.astype(np.complex64)


def make_tiles(n, block, halo, model, alpha, method):
    core = block - 2 * halo
    tiles = []
    gains = []
    for y in range(0, n, core):
        for x in range(0, n, core):
            h, w = min(core, n - y), min(core, n - x)
            kernel = model.kernel(y + (h - 1) / 2 - (n - 1) / 2,
                                  x + (w - 1) / 2 - (n - 1) / 2)
            gain = inverse(transfer(kernel, block), alpha, "cls" if method == "tcls" else method)
            if method in ("fir", "tcls"):
                spatial = fft.fftshift(fft.irfft2(gain, s=(block, block)))
                midpoint = block // 2
                half = min(15, halo)
                cropped = spatial[midpoint-half:midpoint+half+1, midpoint-half:midpoint+half+1]
                if method == "tcls":
                    window = np.hanning(cropped.shape[0]).astype(np.float32)
                    cropped = cropped * window[:, None] * window
                gain = transfer(cropped / cropped.sum(), block)
            tiles.append((y, x, h, w))
            gains.append(gain)
    return np.array(tiles), np.stack(gains)


def restore_tiles(image, tiles, gain, block, halo, batch, xp, transform):
    n = image.shape[0]
    core = block - 2 * halo
    extension = (-n) % core
    source = xp.pad(image, ((halo, halo + extension), (halo, halo + extension)), mode="reflect")
    output = xp.empty_like(image)
    workspace = xp.empty((min(batch, len(tiles)), block, block), dtype=image.dtype)
    for start in range(0, len(tiles), batch):
        subset = tiles[start:start + batch]
        work = workspace[:len(subset)]
        for i, (y, x, _, _) in enumerate(subset):
            work[i] = source[y:y + block, x:x + block]
        spectrum = transform.rfft2(work)
        spectrum *= gain[start:start + len(subset)]
        filtered = transform.irfft2(spectrum, s=(block, block))
        for i, (y, x, h, w) in enumerate(subset):
            output[y:y+h, x:x+w] = filtered[i, halo:halo+h, halo:halo+w]
    return output

