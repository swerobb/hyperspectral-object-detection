
# Hyperspectral Object Detection

A deep learning-based object detection system for hyperspectral imagery using 16-channel spectral data. The system integrates hyperspectral image reconstruction, dataset processing, model training, evaluation, inference, and detection visualization.

## Overview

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

The detection system uses a pretrained Faster R-CNN model with a ResNet-50 backbone and Feature Pyramid Network (FPN).

The original architecture has been adapted for hyperspectral object detection through the following modifications:

- Replacement of the original three-channel input convolution with a 16-channel convolution
- Adaptation of pretrained convolutional weights
- Replacement of the classification and bounding box prediction layers
- Support for 18 object classes and one background class
- Hyperspectral-specific input preprocessing and normalization

## Processing Pipeline

```text
Raw Hyperspectral Image
          |
Spectral Cube Reconstruction
          |
Tensor Conversion and Normalization
          |
Faster R-CNN
          |
Bounding Boxes, Class Labels, Confidence Scores
          |
Evaluation and Visualization
```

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
├── src/
│   └── hyperspectral_detector/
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
