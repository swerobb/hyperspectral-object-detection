import torch
from torch import nn

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def create_model(num_classes=19):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")

    # Original first layer expects 3 RGB channels.
    old_conv = model.backbone.body.conv1

    # Replace it with a layer that accepts 16 spectral channels.
    new_conv = nn.Conv2d(
        in_channels=16,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False
    )

    # Use the pretrained RGB weights as a starting point
    # for the new 16-channel layer.
    with torch.no_grad():
        average_weights = old_conv.weight.mean(
            dim=1,
            keepdim=True
        )

        expanded_weights = average_weights.repeat(
            1,
            16,
            1,
            1
        )

        expanded_weights *= 3 / 16

        new_conv.weight.copy_(expanded_weights)

    model.backbone.body.conv1 = new_conv

    # Replace the prediction layer for:
    # 18 object classes + 1 background class.
    in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    # Faster R-CNN normally has RGB normalization values.
    # It now needs 16 values instead of 3.
    model.transform.image_mean = [0.0] * 16
    model.transform.image_std = [1.0] * 16

    return model