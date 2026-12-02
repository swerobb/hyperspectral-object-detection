
# Hyperspectral Object Detection
# Hyperspectral Object Detection

Exploring object detection beyond conventional RGB imagery
using 16-channel spectral data and deep learning.

## Overview

### What is Hyperspectral Imaging?

While conventional cameras capture three color channels
(red, green, and blue), hyperspectral imaging captures light
across numerous narrow spectral bands, revealing information
about objects and materials beyond their visible appearance.

<p align="center">
  <img src="assets/hyperspectral_overview.png" width="100%" alt="Hyperspectral imaging comparison">
</p>

*AI-generated educational illustration.*

### Why Hyperspectral Object Detection?

Two objects may appear identical in a conventional photograph
but exhibit different spectral signatures. These differences
can provide additional information for object detection
and material discrimination.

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



Unlike conventional RGB imagery, hyperspectral imagery captures information across multiple spectral bands. This project investigates the use of spectral information for object detection by adapting a pretrained Faster R-CNN architecture to process 16-channel hyperspectral images.

## Features

- Reconstruction of raw hyperspectral sensor mosaics into 16-channel spectral cubes
- XML annotation parsing and bounding box validation
- Dataset statistics and class distribution analysis
- Reproducible training, validation, and testing splits
- Custom PyTorch Dataset and DataLoader integration
- Faster R-CNN adapted for 16-channel input
- Configurable model training
- Model weight serialization and loading
- Object detection evaluation using mean Average Precision (mAP)
- Standalone image inference without annotations
- Spectral band and bounding box visualization
- Command-line interface
- Automated unit testing

## Dataset

The application uses VIS hyperspectral imagery from the Hyperspectral Object Detection Challenge 2026 dataset.

The labeled dataset contains 2,998 matched image-annotation pairs across 18 object classes.

| Dataset | Images |
|---------|-------:|
| Training | 2,398 |
| Validation | 300 |
| Testing | 300 |
| Total | 2,998 |

Dataset splitting uses a fixed random seed of 42 to ensure reproducibility.


## Model Architecture

The system adapts a pretrained Faster R-CNN with a ResNet-50
backbone and Feature Pyramid Network (FPN) to process
16-channel hyperspectral imagery.

<p align="center">
  <img src="assets/model_architecture.png" width="100%" alt="Faster R-CNN model architecture">
</p>

*AI-generated architectural illustration.*

### Architectural Modifications

| Component | Modification |
|---|---|
| Input layer | Expanded from 3 to 16 channels |
| Convolutional weights | Adapted pretrained RGB weights |
| Prediction layers | Customized classification and bounding box prediction |
| Classification | 18 object classes and one background class |
| Preprocessing | Adapted for spectral input normalization |


## Processing Pipeline

From raw sensor measurements to object detection, the system
transforms spectral data into model inputs and detection outputs.

<p align="center">
  <img src="assets/processing_pipeline.png" width="100%" alt="Hyperspectral object detection pipeline">
</p>

*AI-generated pipeline illustration.*



## Hyperspectral Image Processing

The following AI-generated illustrations demonstrate the
conceptual stages of the hyperspectral processing pipeline.

### Raw Sensor Mosaic

The original VIS sensor format arranges spectral measurements
in a repeating 4 × 4 mosaic pattern.

![Illustrative raw sensor mosaic](assets/raw_mosaic.png)

### Spectral Cube Reconstruction

The reconstruction process converts a raw sensor mosaic into
a 16-channel hyperspectral cube, with each channel representing
a different spectral band.

![Illustrative 16-channel hyperspectral cube](assets/spectral_bands.png)

### Ground-Truth Annotation

The annotation processing pipeline extracts object class labels
and bounding box coordinates from XML files.

![Illustrative bounding box annotation](assets/ground_truth.png)

The bounding box above is illustrative and does not represent
an actual dataset annotation or model-generated prediction.

## Technologies

- Python
- PyTorch
- Torchvision
- TorchMetrics
- NumPy
- Pillow
- Matplotlib
- pytest
- Git

## Installation

Clone the repository:

```bash
git clone https://github.com/swerobb/hyperspectral-object-detection.git
cd hyperspectral-object-detection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

The application has been tested using Python 3.13.5 on macOS.

## Dataset Setup

The dataset must be obtained separately and placed inside the project's data directory using the following structure:

```text
data/
└── hyperspectral-object-detection-challenge-2026/
    └── data_train/
        └── data_train/
            ├── VIS/
            └── Annotations/
                └── VIS/
```

Dataset files and generated model weights are excluded from version control.

## Usage

### Training

Perform a single-batch functionality test:

```bash
python train.py --epochs 1 --max-batches 1
```

Train for one complete epoch:

```bash
python train.py --epochs 1
```

Train for multiple epochs:

```bash
python train.py --epochs 10
```

Model weights are saved to `model.pth`. Each successful training run overwrites the previous weights file.

### Evaluation

Evaluate five validation images:

```bash
python evaluate.py --split val --max-images 5
```

Evaluate the complete validation dataset:

```bash
python evaluate.py --split val
```

Evaluate the held-out test dataset:

```bash
python evaluate.py --split test
```

The evaluation pipeline reports:

- mAP
- mAP@50
- mAP@75

### Prediction

Generate predictions for a validation image:

```bash
python predict.py --index 2 --channel 5 --threshold 0.05
```

Generate predictions for a standalone hyperspectral image:

```bash
python predict.py --image path/to/image.png --channel 5 --threshold 0.05
```

The prediction interface supports image selection, spectral channel selection, and confidence threshold filtering.

Prediction and evaluation require previously saved model weights.

### Testing

Run the automated test suite:

```bash
python -m pytest -v
```


## Project Structure

```text
hyperspectral-object-detection/
├── assets/
│   ├── ground_truth.png
│   ├── hyperspectral_overview.png
│   ├── model_architecture.png
│   ├── processing_pipeline.png
│   ├── raw_mosaic.png
│   └── spectral_bands.png
├── src/
│   └── hyperspectral_detector/
│       ├── __init__.py
│       ├── annotations.py
│       ├── config.py
│       ├── cube.py
│       ├── data_loader.py
│       ├── dataset.py
│       ├── model.py
│       ├── preprocessing.py
│       ├── pytorch_dataset.py
│       ├── splits.py
│       └── visualization.py
├── tests/
│   ├── test_annotations.py
│   ├── test_cube.py
│   └── test_splits.py
├── create_splits.py
├── dataset_summary.py
├── generate_examples.py
├── inspect_image.py
├── inspect_model.py
├── inspect_pytorch_dataset.py
├── train.py
├── evaluate.py
├── predict.py
├── pyproject.toml
├── .gitignore
└── README.md
```

## Development Status

The end-to-end object detection pipeline has been implemented and functionally verified, including training, model serialization, evaluation, inference, and visualization.

Extended model training and comprehensive performance evaluation have not yet been completed. Current model weights are intended for functionality testing rather than reliable object detection.

## Future Development

- Extended model fine-tuning
- Hyperparameter optimization
- GPU-accelerated training
- Training checkpoint management
- Comprehensive detection performance analysis
- Alternative object detection architectures
- Spectral band contribution analysis
- Expanded automated test coverage
