import numpy as np
from scipy import fft
from scipy.signal import convolve2d

from src.operators import RadialPSF, forward, inverse, make_tiles, restore_tiles, transfer


class FixedPSF:
    def kernel(self, y, x):
        return np.array([[0, 0, 0], [0.125, 0.75, 0.125], [0, 0, 0]], np.float32)


def test_source_overlap_forward_matches_linear_reference():
    rng = np.random.default_rng(7)
    image = rng.random((31, 31), dtype=np.float32)
    model = FixedPSF()
    np.testing.assert_allclose(forward(image, model, stride=8),
                               convolve2d(image, model.kernel(0, 0), mode="same"),
                               atol=8e-7)


def test_overlap_save_preserves_constant_at_partial_tiles():
    n = 77
    block, halo = 32, 5
    tiles, gains = make_tiles(n, block, halo, FixedPSF(), 0.01, "fir")
    image = np.full((n,n), 0.75, dtype=np.float32)
    result = restore_tiles(image, tiles, gains, block, halo, 4, np, fft)
    np.testing.assert_allclose(image, result, atol=1e-6)


def test_transfer_convolves_around_correct_pixel_with_asymmetry():
    const = np.zeros((5, 5), dtype=np.float32)
    const[4, 2] = 1
    otf = transfer(const, 32)
    image = np.zeros((32, 32), np.float32)
    image[10, 12] = 1
    result = fft.irfft2(fft.rfft2(image) * otf)
    np.testing.assert_array_equal(np.unravel_index(result.argmax(), result.shape), (12, 12))
    assert inverse(otf, 0.1, "cls")[0, 0] == 1


def test_rotates_positive_canonical_row_into_positive_col():
    model = RadialPSF.__new__(RadialPSF)
    model.radii = np.array([0.0, 1.0])
    model.kernels = np.zeros((2, 7, 7), np.float32)
    model.kernels[:, 5, 3] = 1
    model.pitch = 1.0
    rotated = model.kernel(0, 1)
    np.testing.assert_array_equal(np.unravel_index(rotated.argmax(), rotated.shape), (3, 5))
