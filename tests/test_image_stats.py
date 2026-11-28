import numpy as np
from image_stats.image_stats import channel_histogram, color_moments, edge_density


def test_statistics_on_synthetic_image():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, 20:, :] = 255
    assert channel_histogram(image).shape == (3, 32)
    assert 0 <= edge_density(image[:, :, 0]) <= 1
    moments = color_moments(image)
    assert moments["mean"].shape == (3,)
