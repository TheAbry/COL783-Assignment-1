import numpy as np
import matplotlib.pyplot as plt
import colorsys
from PIL import Image

def hsi_to_rgb(h, s, i):
    h = h * 2 * np.pi  
    r = 0
    g = 0
    b = 0

    if (0 <= h) and (h < 2 * np.pi / 3):
        b = i * (1 - s)
        r = i * (1 + s * np.cos(h) / np.cos(np.pi / 3 - h))
        g = 3 * i - (r + b)

    if (2 * np.pi / 3 <= h) and (h < 4 * np.pi / 3):
        h -= 2 * np.pi / 3
        r = i * (1 - s)
        g = i * (1 + s * np.cos(h) / np.cos(np.pi / 3 - h))
        b = 3 * i - (r + g)
    if (4 * np.pi / 3 <= h)and (h < 2 * np.pi):
        h -= 4 * np.pi / 3
        g = i * (1 - s)
        b = i * (1 + s * np.cos(h) / np.cos(np.pi / 3 - h))
        r = 3 * i - (b + g)

    if any(c < 0 or c > 1 for c in (r, g, b)):
        return 1, 0, 0
    return r, g, b

def generate_hsi_image(hue, saturation_const=None, intensity_const=None):
    size = 256
    image = np.zeros((size, size, 3))
    
    for y in range(size):
        for x in range(size):
            if saturation_const is None and intensity_const is None:
                s = x / (size - 1)
                i = y / (size - 1)
                image[y, x] = hsi_to_rgb(hue, s, i)
            elif saturation_const is not None:
                h = x / (size - 1)
                i = y / (size - 1)
                image[y, x] = hsi_to_rgb(h, saturation_const, i)
            elif intensity_const is not None:
                h = x / (size - 1)
                s = y / (size - 1)
                image[y, x] = hsi_to_rgb(h, s, intensity_const)
    
    return image

def save_hsi_image(image, filename):
    image = (image * 255).astype(np.uint8)
    im = Image.fromarray(image)
    im.save(filename)

hue_value = 0.33  
saturation_value = 0.5  
intensity_value = 0.5  

hsi_hue_constant = generate_hsi_image(hue_value)
hsi_saturation_constant = generate_hsi_image(None, saturation_const=saturation_value)
hsi_intensity_constant = generate_hsi_image(None, intensity_const=intensity_value)

hue_constant_filename = "hue_constant.png"
saturation_constant_filename = "saturation_constant.png"
intensity_constant_filename = "intensity_constant.png"

save_hsi_image(hsi_hue_constant, hue_constant_filename)
save_hsi_image(hsi_saturation_constant, saturation_constant_filename)
save_hsi_image(hsi_intensity_constant, intensity_constant_filename)