# Hyperspectral Object Detection

Deep learning-based object detection using 16-channel
hyperspectral imagery and a modified Faster R-CNN architecture.

## Overview

### What is Hyperspectral Imaging?

A conventional RGB image consists of three spectral channels:
red, green, and blue. Hyperspectral imaging extends this
concept by capturing light across a greater number of
narrower spectral bands.

In this project, each image contains **16 spectral bands
instead of the conventional three**, providing more detailed
spectral information about objects and materials within a scene.

This additional information can help distinguish objects
that appear visually similar in conventional RGB images
but have different spectral characteristics.

<p align="center">
  <img src="assets/hyperspectral_overview.png" width="100%" alt="Hyperspectral imaging comparison">
</p>

*AI-generated educational illustration.*

<table>
  <tr>
    <td width="50%">
      <h2>16</h2>
      Spectral channels
    </td>
    <td width="50%">
      <h2>2,998</h2>
      Labeled images
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h2>18</h2>
      Object categories
    </td>
    <td width="50%">
      <h2>Faster R-CNN</h2>
      Detection architecture
    </td>
  </tr>
</table>

## Model Performance

The final model was evaluated on 300 held-out hyperspectral
test images.

<table>
  <tr>
    <td width="33%">
      <h2>63.29%</h2>
      mAP
    </td>
    <td width="33%">
      <h2>94.00%</h2>
      mAP@50
    </td>
    <td width="33%">
      <h2>77.89%</h2>
      mAP@75
    </td>
  </tr>
</table>

## Detection Results

![Hyperspectral object detection results](assets/successful_detection.png)

- **Green bounding boxes:** Ground-truth annotations.
- **Red bounding boxes:** Model-generated predictions.
- **Percentages:** Prediction confidence scores.

Although only one spectral band is displayed, the model
processes all 16 spectral bands when generating predictions.

## Key Engineering Features

- Reconstruction of raw sensor mosaics into hyperspectral cubes
- Adaptation of pretrained Faster R-CNN for 16-channel input
- Custom PyTorch Dataset and DataLoader integration
- Gradient accumulation for memory-efficient training
- Resumable training and evaluation sessions
- Mid-epoch checkpoint management
- Early stopping and best-model preservation
- Experiment tracking and performance visualization
- Automated unit testing

## Dataset

The project uses visible-spectrum (VIS) hyperspectral imagery
containing 2,998 labeled images across 18 object categories.

| Dataset | Images |
|---|---:|
| Training | 2,398 |
| Validation | 300 |
| Testing | 300 |
| **Total** | **2,998** |

Dataset splitting uses a fixed random seed of 42 to ensure
reproducibility.

## Model Architecture

The system adapts a pretrained Faster R-CNN with a ResNet-50
backbone and Feature Pyramid Network (FPN) to process
16-channel hyperspectral imagery.

![Model architecture](assets/model_architecture.png)

*AI-generated architectural illustration.*

### Architectural Modifications

| Component | Modification |
|---|---|
| Input layer | Expanded from 3 to 16 channels |
| Convolutional weights | Adapted pretrained RGB weights |
| Backbone | ResNet-50 |
| Feature extraction | Feature Pyramid Network |
| Classification | 18 object classes and one background class |
| Prediction layers | Customized classification and bounding box regression |
| Preprocessing | Adapted for spectral input normalization |

## Processing Pipeline

![Processing pipeline](assets/processing_pipeline.png)

*AI-generated pipeline illustration.*

### Raw Sensor Mosaic

The original sensor format arranges spectral measurements
in a repeating 4 × 4 mosaic pattern.

![Raw sensor mosaic](assets/raw_mosaic.png)

### Spectral Cube Reconstruction

The raw mosaic is reconstructed into a 16-channel
hyperspectral cube, preserving each spectral band as
an independent channel.

![Spectral cube reconstruction](assets/spectral_bands.png)

### Ground-Truth Annotations

Object class labels and bounding box coordinates are
extracted from XML annotation files and converted into
the format required by the object detection model.

![Ground-truth annotation](assets/ground_truth.png)

*The preceding processing images are educational illustrations.*

## Training Strategy

Model development progressed from small-scale experiments
to full-dataset training, allowing the processing pipeline
and learning behavior to be verified incrementally.

| Experiment | Training Images |
|---|---:|
| Initial functionality testing | 20 |
| Small-scale experiment | 100 |
| Intermediate experiment | 300 |
| Full dataset experiment | 2,398 |

### Resource-Efficient Training

Training was performed on an Apple M2 MacBook Pro with
16 GB of unified memory.

To accommodate hardware constraints, the training pipeline
incorporates gradient accumulation, resumable training
sessions, checkpoint recovery, and GPU acceleration
through Apple MPS.

**Gradient Accumulation**

The model processes one image at a time while accumulating
gradients across two consecutive images before updating
its weights. This reduces simultaneous memory requirements.

**Session-Based Training**

Training and evaluation are divided into resumable sessions
of 50 images. Progress is saved between sessions, allowing
the full dataset to be processed without requiring
uninterrupted execution.

**Checkpoint Management**

Model weights, optimizer state, and training progress are
preserved in checkpoints. The best-performing model is
saved separately according to validation mAP.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Stochastic Gradient Descent |
| Learning rate | 0.005 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Batch size | 1 |
| Gradient accumulation steps | 2 |
| Effective batch size | 2 |
| Session size | 50 images |
| Training device | Apple MPS |
| Best model epoch | 5 |

## Training Performance

![Training performance dashboard](assets/final_training_progress.png)

| Epoch | Validation mAP |
|---:|---:|
| 1 | 40.35% |
| 2 | 51.23% |
| 3 | 56.72% |
| 4 | 59.05% |
| 5 | **61.22%** |

The selected model achieved 65.96% training mAP and
61.22% validation mAP, resulting in a generalization
gap of approximately 4.73 percentage points.

Training was manually discontinued during the sixth
epoch due to computational constraints. The best-performing
model from epoch five was preserved for final evaluation.

## Error Analysis

### Missed Detection

![Missed object detection](assets/missed_detection.png)

The model failed to detect an annotated table tennis ball
at the default confidence threshold of 50%.

Potential contributing factors include small object size,
low contrast, background similarity, and challenging
lighting conditions.

### Low-Confidence Predictions

![Low-confidence predictions](assets/low_confidence_detection.png)

Reducing the confidence threshold to 10% revealed additional
predictions, but neither correctly matched the annotated object.

This illustrates the trade-off between precision and recall:
lower confidence thresholds may introduce false positives
without necessarily recovering missed objects.

## Limitations and Future Development

- Detection is limited to the 18 trained object categories.
- Small objects and complex backgrounds remain challenging.
- Generalization to different hyperspectral sensors has
  not been established.
- Individual spectral band contributions have not been measured.
- Comparative performance against an RGB-only baseline
  has not been established.

Future development could include alternative detection
architectures, spectral band analysis, data augmentation,
and further hyperparameter optimization.

## Technologies

- Python
- PyTorch
- Torchvision
- TorchMetrics
- NumPy
- Pillow
- Matplotlib
- Apple MPS
- pytest
- Git

## Project Structure

```text
hyperspectral-object-detection/
├── assets/
├── src/
│   └── hyperspectral_detector/
│       ├── annotations.py
│       ├── config.py
│       ├── cube.py
│       ├── data_loader.py
│       ├── dataset.py
│       ├── evaluation.py
│       ├── experiment_tracker.py
│       ├── model.py
│       ├── preprocessing.py
│       ├── pytorch_dataset.py
│       ├── splits.py
│       └── visualization.py
├── tests/
├── train.py
├── training_manager.py
├── evaluate.py
├── predict.py
├── plot_training.py
├── pyproject.toml
└── README.md
```

## Testing

Automated unit tests verify annotation parsing, spectral
cube reconstruction, and reproducible dataset splitting.

**Test results: 3 passed, 0 failed.**

## Development Status

The hyperspectral object detection system has been
implemented, trained, and evaluated, achieving
63.29% mAP and 94.00% mAP@50 on the held-out test dataset.

The repository contains the implementation and performance
visualizations. Dataset files and trained model weights
are stored separately.