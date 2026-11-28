import numpy as np


def channel_histogram(image, bins=32):
    arrays = [image[..., c].ravel() for c in range(image.shape[-1])]
    return np.stack([np.histogram(a, bins=bins, range=(0, 256))[0] for a in arrays])


def edge_density(gray):
    values = np.asarray(gray, float)
    gx = np.zeros_like(values)
    gy = np.zeros_like(values)
    gx[:, 1:] = np.diff(values, axis=1)
    gy[1:, :] = np.diff(values, axis=0)
    return float(np.mean(np.hypot(gx, gy) > 40))


def color_moments(image):
    pixels = image.reshape(-1, image.shape[-1]).astype(float) / 255
    return {"mean": pixels.mean(axis=0), "std": pixels.std(axis=0)}
