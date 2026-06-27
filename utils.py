import numpy as np
import cv2

def minmax_normalize(img: np.ndarray, vmin: float, vmax: float):
    """
    normalization operation

    :param img:     input image
    :param vmin:    Minimum values in the image
    :param vmax:    Maximum values in the image
    :return:        Normalized image
    """
    img = 2 * (img - vmin) / (vmax - vmin) - 1
    return img


def minmax_denormalize(img: np.ndarray, vmin: float, vmax: float):
    """
    denormalization operation

    :param img:     input image
    :param vmin:    Minimum values in the image
    :param vmax:    Maximum values in the image
    :return:        Denormalized image
    """
    return ((img + 1) / 2) * (vmax - vmin) + vmin