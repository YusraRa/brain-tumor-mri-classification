# Brain Tumor MRI Classification: Data-Leakage Audit, CNNs and SmoothGrad

Four-class classification of brain MRI slices (glioma, meningioma, pituitary tumor, no tumor) with three CNNs, preceded by a duplicate and leakage audit of the public datasets and followed by SmoothGrad saliency maps.

The main point of the project is the audit. Public brain-MRI datasets on Kaggle are widely used, and reported accuracies above 99% are common. We found that a large share of their test images also appear in their training sets. After removing them, we trained and compared the models on deduplicated data.

> Course project, Practicum in Data (Dr. Louis Shekhtman), MA in Information Science, Bar-Ilan University, 2024/25. Group project. See [Team and contributions](#team-and-contributions).

## 1. Data audit

Two public Kaggle datasets were downloaded:

| Dataset | Train | Test | Test images duplicated in train |
|---|---:|---:|---:|
| [Sartaj Bhuvaji, *Brain Tumor Classification (MRI)*](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) | 2,870 | 394 | 251 (**63.7%**) |
| [Masoud Nickparvar, *Brain Tumor MRI Dataset*](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | 5,712 | 1,311 | 216 (16.5%) |

Each image was hashed (grayscale, resized to 128×128, MD5) to find exact duplicates:

- **2,974 duplicate copies** across the 10,287 downloaded images (2,201 duplicate groups).
- **2,154 images are shared between the two datasets**, so Sartaj is mostly a subset of Nickparvar. Sartaj was dropped.
- Within Nickparvar, all train-test duplicates (216) were removed from the test set, and internal duplicates (207 in train, 3 in test) were removed, keeping one copy of each.

**Final data (Nickparvar only, 6,597 images):** 4,679 train / 826 validation (stratified 85/15 split of the training folder) / 1,092 held-out test.

![Identical image in the Sartaj training and test sets](figures/train_test_duplicate_example.png)

## 2. Models

All three were trained with mild augmentation only (±5° rotation, ±3% shift/zoom, ±5% brightness, no flips), early stopping and LR reduction on validation loss, and checkpointing of the best validation-loss epoch.

| Model | Input | Notes |
|---|---|---|
| Baseline CNN | 150×150 | 3 conv blocks, dense head, dropout 0.5 |
| Improved CNN | 150×150 | 4 conv blocks with BatchNorm, global average pooling, dropout 0.4, class weights |
| VGG16 (transfer learning) | 224×224 | ImageNet weights; head trained with frozen base, then last 4 layers fine-tuned (LR 1e-5), L2 + dropout |

## 3. Results (held-out test set, n = 1,092)

| Model | Accuracy | Macro-F1 | Meningioma F1 (hardest class) |
|---|---:|---:|---:|
| Baseline CNN | 94.7% | 0.940 | 0.866 |
| **Improved CNN** | **98.2%** | **0.979** | **0.955** |
| VGG16 fine-tuned | 96.2% | 0.957 | 0.899 |

Meningioma was the hardest class for all three models. For the improved CNN, 13 of its 20 test errors are glioma–meningioma confusions.

<img src="figures/confusion_matrix_improved_cnn.png" width="420" alt="Confusion matrix, improved CNN">

## 4. Explainability: SmoothGrad

Grad-CAM was tried first. It was dropped because the reloaded Sequential models did not expose the internal graph it needs. SmoothGrad needs only input gradients: the gradient is averaged over 48 noisy copies of each image (σ = 0.10), and the top 15% of the map is kept.

Below are the highest-confidence correct test images for each class (VGG16):

![SmoothGrad maps, VGG16](figures/smoothgrad_vgg16.png)

**How to read these:** in the meningioma example, the attribution concentrates on the lesion. In the glioma and pituitary examples it is diffuse and partly falls on the skull and orbits. So SmoothGrad does **not** confirm that the models rely on the tumor itself across classes. That is still an open question, and a quantitative check (for example, overlap with tumor masks) would be needed to answer it.

## 5. Limitations

- **Exact duplicates only.** Hashing catches pixel-identical images after resizing. It misses near-duplicates (adjacent slices of the same patient, re-encoded copies). The data has no patient IDs, so the split is by image, not by patient, and test accuracy is probably optimistic.
- The test set was used to compare the three models, and there was no separate selection set. Each model was trained once, so there are no confidence intervals and no repeated seeds.
- The slices mix axial, coronal and sagittal planes, and the source scanners and protocols are unknown.
- This is a course project on public data. It is not a clinical tool.

## Report

The full project report, [report.pdf](report.pdf), covers the literature review, the duplicate analysis, the Grad-CAM attempt and brain-masking experiment, and the discussion.

## How to run

The notebook was developed on Google Colab with a T4 GPU (Python 3.12, TensorFlow/Keras).

1. Get a Kaggle API token (kaggle.com → Settings → API). Do **not** commit it.
2. Open `brain_tumor_mri_classification.ipynb` in Colab and provide the token as described in the first code cell.
3. Run all cells. The datasets are downloaded and deduplicated automatically. Images and model files are not stored in this repository.

## Team and contributions

- **Yusra Rayyan**: contributed mostly to the coding side, and to some of the writing.
- **Haya Abo Salook** and **Shahd Jaber**: contributed parts of the code and co-wrote the project report.

## Report

The full project report, [report.pdf](report.pdf), covers the literature review, the duplicate analysis, the Grad-CAM attempt and brain-masking experiment, and the discussion.
