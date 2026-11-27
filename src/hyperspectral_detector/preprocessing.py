import torch

from hyperspectral_detector.cube import load_hyperspectral_image


def prepare_image(image_path):

    _, cube = load_hyperspectral_image(image_path)

    image = torch.from_numpy(cube)
    image = image.permute(2, 0, 1)
    image = image.float()
    image = image / 432.0

    return image