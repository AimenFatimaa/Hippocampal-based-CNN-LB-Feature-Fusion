# Hippocampal CNN and Laplace–Beltrami Feature Fusion for sMCI–pMCI Classification

## Overview

This repository presents an independent implementation, adapted for research and comparative analysis, of the visual-feature and global-shape-feature fusion approach described by Katabathula et al. (2021).

The original study introduced DenseCNN2 for Alzheimer's disease classification using hippocampal MRI segments and global shape representations. This implementation adapts the implementation visual-plus-shape feature fusion concept to a different classification task: distinguishing stable mild cognitive impairment (sMCI) from progressive mild cognitive impairment (pMCI) using structural MRI data from ADNI.

The implementation consists of two stages:

1. **Handcrafted feature extraction:** extraction of Laplace–Beltrami (LB) spectrum descriptors from approximate left and right hippocampal regions.
2. **Deep learning and feature fusion:** extraction of visual features using a lightweight 3D CNN, followed by fusion with the handcrafted LB descriptors for binary classification.

This is an independent adaptation for research and should not be interpreted as an exact reproduction of the original DenseCNN2 architecture or its hippocampal segmentation and shape-extraction pipeline.

## Research Reference

Katabathula, S., Wang, Q., & Xu, R. (2021). Predict Alzheimer's disease using hippocampus MRI data: a lightweight 3D deep convolutional network model with visual and global shape representations. *Alzheimer's Research & Therapy, 13*, 104.

https://doi.org/10.1186/s13195-021-00837-0

The implementation and experimental adaptation presented here are independent.

## Dataset

The experiments use T1-weighted structural MRI data from the Alzheimer's Disease Neuroimaging Initiative (ADNI).

The classification task is:

- **sMCI (label 0):** stable mild cognitive impairment.
- **pMCI (label 1):** progressive mild cognitive impairment.

| Class | Number of subjects |
|---|---:|
| sMCI | 474 |
| pMCI | 359 |
| **Total** | **833** |

The input volumes are provided in NumPy (`.npy`) format and have undergone prior preprocessing and spatial alignment.

ADNI data are not included in this repository. Access to the dataset is subject to ADNI's data-use requirements.

## Stage 1: Handcrafted LB Spectrum Feature Extraction

The first notebook extracts handcrafted descriptors from approximate left and right hippocampal regions.

### Processing steps

1. Load the preprocessed MRI volume.
2. Resample the volume to `160 × 192 × 160` using trilinear interpolation.
3. Extract left and right hippocampal crops using predefined coordinate ranges.
4. Resize or pad each crop to `60 × 60 × 60`.
5. Downsample each crop to `32 × 32 × 32`.
6. Apply thresholding to obtain a binary representation.
7. Generate a surface mesh using the marching-cubes algorithm.
8. Construct a k-nearest-neighbour graph from the mesh vertices.
9. Compute eigenvalues of the resulting graph Laplacian.
10. Normalize and log-transform the selected eigenvalues to obtain 20 descriptors for each side.

The left and right descriptors are concatenated to form a **40-dimensional handcrafted feature vector per subject**.

### Extracted feature dataset

| Property | Value |
|---|---:|
| Total subjects processed | 833 |
| Left-side descriptors | 20 |
| Right-side descriptors | 20 |
| Total LB descriptors | 40 |
| Output columns | 42 |

The output contains a subject identifier, class label, and 40 feature columns (`lb_feat_0` to `lb_feat_39`).

## Stage 2: 3D CNN and Feature Fusion

The second notebook combines visual information from hippocampal MRI crops with the extracted LB descriptors.

### Visual feature extraction

A lightweight 3D CNN processes the left and right hippocampal crops as two input channels.

The CNN contains:

- Three 3D convolutional layers.
- Batch normalization and ReLU activation.
- Max-pooling operations.
- Adaptive global average pooling.
- A fully connected layer producing a 64-dimensional visual representation.

### Feature fusion and classification

The 64-dimensional CNN representation is concatenated with the 40-dimensional LB feature vector.

| Feature representation | Dimensions |
|---|---:|
| CNN visual features | 64 |
| Handcrafted LB features | 40 |
| Combined representation | 104 |

The fused representation is passed through a fully connected classification head with 128 hidden units, batch normalization, dropout, and a final binary classification layer.

The model contains **33,817 trainable parameters**.

### Training configuration

| Parameter | Configuration |
|---|---|
| Optimizer | SGD |
| Learning rate | 0.001 |
| Momentum | 0.9 |
| Weight decay | 0.02 |
| Loss function | Binary Cross-Entropy with Logits |
| Batch size | 4 |
| Training epochs | 100 |
| Random seed | 42 |
| Model selection | Lowest validation loss |
| LB feature scaling | StandardScaler fitted on training data |

The dataset was divided into stratified training, validation, and test subsets.

| Subset | Subjects |
|---|---:|
| Training | 583 |
| Validation | 125 |
| Testing | 125 |
| **Total** | **833** |

## Experimental Results

The following results were obtained from the reported single train-validation-test split.

### Test-set performance

| Metric | Score |
|---|---:|
| Accuracy | 0.5840 |
| Precision (pMCI) | 0.5192 |
| Recall (pMCI) | 0.5000 |
| F1-score (pMCI) | 0.5094 |

### Confusion matrix

| Actual / Predicted | sMCI | pMCI |
|---|---:|---:|
| sMCI | 46 | 25 |
| pMCI | 27 | 27 |

These results represent the performance of this implementation on the reported test split. They should not be interpreted as results reported by the original publication.

## Visualizations

The model notebook includes:

- Training and validation loss curves.
- Training and validation accuracy curves.
- UMAP projection of the 64-dimensional CNN visual representations.
- UMAP projection of the 128-dimensional fused representations.

The UMAP visualizations provide an exploratory comparison of the learned feature representations before and after fusion.

## Repository Structure

```text
sMCI-pMCI-Hippocampal-CNN-LB-Feature-Fusion/
│
├── README.md
│
├── notebooks/
│   ├── 01_LB_Spectrum_Feature_Extraction.ipynb
│   └── 02_Hippocampal_CNN_LB_Feature_Fusion.ipynb
│
└── figures/
    ├── training_validation_curves.png
    ├── umap_cnn_visual_features.png
    └── umap_fused_cnn_lb_features.png
```

## Dependencies

The implementation uses:

- Python
- PyTorch
- NumPy
- NiBabel
- Pandas
- SciPy
- scikit-learn
- scikit-image
- Joblib
- tqdm
- Matplotlib
- UMAP-learn
Implemented on: Kaggle(NVIDIATeslaP100,16GBVRAM) +PyTorch

## Implementation Notes and Limitations

- The hippocampal regions are extracted using predefined coordinate-based crops rather than a dedicated anatomical hippocampal segmentation model.
- The handcrafted descriptors are generated using a thresholded crop representation and a k-nearest-neighbour graph Laplacian. This is an implementation-specific approximation and should not be described as an exact reproduction of the original paper's surface-based LB operator.
- The eigenvalue computation produces warnings for some small graphs. The feature extraction code includes exception handling, but the resulting descriptors should be checked for zero-valued fallback outputs and other numerical issues.
- The anatomical accuracy of the coordinate-based crops depends on the spatial alignment and orientation of the input MRI volumes.
- The reported classification metrics are based on one stratified split and do not establish performance across independent datasets or repeated cross-validation.
- UMAP is used for exploratory visualization and not as an independent measure of classification performance.

## Data Availability

ADNI MRI data are not redistributed in this repository. Researchers must obtain the data through the official ADNI data access process.

The notebooks require appropriately preprocessed MRI volumes and the LB feature CSV generated by the first notebook. A sample of LB features CSV has been attached in repository. Input paths should be updated to match the local dataset organization.

## Citation
Katabathula, S., Wang, Q., & Xu, R. (2021). Predict Alzheimer's disease using hippocampus MRI data: a lightweight 3D deep convolutional network model with visual and global shape representations. *Alzheimer's Research & Therapy, 13*, 104. https://doi.org/10.1186/s13195-021-00837-0
