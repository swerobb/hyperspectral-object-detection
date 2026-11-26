from hyperspectral_detector.model import create_model


model = create_model()

print(
    "Input channels:",
    model.backbone.body.conv1.in_channels
)

print(
    "Output classes:",
    model.roi_heads.box_predictor.cls_score.out_features
)