# Cardiovascular Disease Classification

The goal is to predict whether a patient has cardiovascular disease (`cardio = 1`) from basic clinical and lifestyle data. The project walks through a complete pipeline: data cleaning, feature selection with information gain, LDA dimensionality reduction, a parametric linear classifier, a decision tree, and several neural network architectures, ending with a side-by-side comparison of all methods.

<!-- IMAGE: optional banner / overview figure. Remove this comment if you don't use one. -->
<!-- ![Overview](figures/comparison_accuracy_balanced.png) -->

## Dataset

[Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (Kaggle).

| Property | Value |
|---|---|
| Samples | 70,000 (69,971 after cleaning) |
| Features | 11 input features + `age_years` |
| Classes | 2 (`cardio = 0` healthy, `cardio = 1` disease), almost perfectly balanced (~50/50) |
| Missing values | none |

| Feature | Type | Description |
|---|---|---|
| `age` / `age_years` | numeric | age in days / years (`age` dropped as redundant) |
| `gender` | categorical | 1 = female, 2 = male |
| `height`, `weight` | numeric | cm, kg |
| `ap_hi`, `ap_lo` | numeric | systolic / diastolic blood pressure |
| `cholesterol`, `gluc` | categorical | 1 normal, 2 above normal, 3 well above normal |
| `smoke`, `alco`, `active` | binary | smoking, alcohol intake, physical activity |

## Pipeline

### 1. Data analysis and cleaning

- **Invalid values:** 29 patients with zero or negative blood pressure were removed (a negligible share of 70k).
- **Outliers:** numeric features were clipped to the IQR range `[Q1 - 1.5·IQR, Q3 + 1.5·IQR]`. Clipping fixes absurd values (e.g. `ap_hi = 16020`) without losing any samples.
- **Encoding:** one-hot encoding (with `drop_first`) for `gender`, `cholesterol` and `gluc`; `smoke`, `alco` and `active` were already binary.

| Before outlier handling | After outlier handling |
|---|---|
| ![Boxplot before](figures/boxplot_before_outliers.png) | ![Boxplot after](figures/boxplot_after_outliers.png) |
| ![Histograms before](figures/hist_before_outliers.png) | ![Histograms after](figures/hist_after_outliers.png) |

### 2. Feature selection

Information gain was computed for every feature (continuous features discretized into 20 bins). Blood pressure dominates, followed by age, high cholesterol and weight; lifestyle features (smoking, alcohol, gender) carry almost no information about the class.

| Rank | Feature | IG |
|---|---|---|
| 1 | `ap_hi` | 0.1688 |
| 2 | `ap_lo` | 0.1062 |
| 3 | `age_years` | 0.0442 |
| 4 | `cholesterol_3` | 0.0278 |
| 5 | `weight` | 0.0255 |
| 6 | `cholesterol_2` | 0.0048 |
| 7 | `gluc_3` | 0.0036 |
| 8 | `gluc_2` | 0.0020 |
| 9 | `active` | 0.0009 |
| 10 | `height` | 0.0007 |

Mutual correlation of the top 10 features was measured with the **Pearson** coefficient. Most pairs are weakly correlated (mean |r| = 0.105); the strongest pair is `ap_hi`-`ap_lo` (|r| = 0.727).

| Correlation matrix | Distribution of coefficients |
|---|---|
| ![Correlation matrix](figures/correlation_matrix.png) | ![Correlation distribution](figures/correlation_distribution.png) |

The two features most correlated with the class are `ap_hi` and `ap_lo`:

![Class distribution](figures/class_distribution.png)

### 3. Dimensionality reduction (LDA)

With two classes, LDA yields at most one discriminant component, which by construction carries 100% of the between-class variance, so **1 dimension** is enough to exceed the 80% threshold. The Fisher discriminant ratio on that axis is **0.617**, meaning moderate separability with noticeable class overlap.

| Cumulative explained variance | Class separability on the LDA axis |
|---|---|
| ![LDA variance](figures/lda_variance.png) | ![LDA separability](figures/lda_separability.png) |

### 4. Parametric classification

A **linear classifier based on the desired output** (least-squares solution) was trained on the 1D LDA projection. LDA itself was fit on the training set only, so the 20% test set stays fully independent.

| Decision threshold | Confusion matrix (test set) |
|---|---|
| ![Linear threshold](figures/linear_classifier_threshold.png) | ![Parametric confusion](figures/parametric_confusion.png) |

### 5. Non-parametric classification (decision tree)

Maximum tree depth was tuned with 5-fold cross-validation on the training set. The optimum is **depth = 5** (CV accuracy 73.23%); deeper trees start to overfit. Feature importance confirms the IG ranking: `ap_hi` alone accounts for ~79% of the splits' importance.

| Accuracy vs. depth | Confusion matrix (test set) |
|---|---|
| ![Tree depth](figures/tree_depth.png) | ![Tree confusion](figures/tree_confusion.png) |

![Feature importance](figures/tree_importance.png)
![Tree visualization](figures/tree_visualization.png)

### 6. Neural networks

Networks were built in **PyTorch** (Adam, binary cross-entropy, 15% of the training set held out for validation). Three architectures were compared:

| Architecture | Role | Activation |
|---|---|---|
| `(2,)` | too few neurons (underfitting) | tanh |
| `(16, 8)` | good structure | Leaky ReLU |
| `(256, 256, 256)` | too many neurons, protected | ReLU |

**Choice of activation functions:** the small `(2,)` network uses **tanh** because ReLU suffers from the *dying ReLU* problem: a neuron whose input stays negative outputs zero and gets zero gradient, so it stops learning permanently. With only two neurons, losing even one would cripple the network, while tanh always passes a gradient. The larger networks use **ReLU / Leaky ReLU** because tanh saturates for large inputs (its derivative approaches zero), which causes *vanishing gradients* as the network gets deeper. ReLU does not saturate for positive inputs, and Leaky ReLU additionally keeps a small slope for negative inputs, which also prevents dead neurons. The activation sweep below compares all four activations on the validation set.

The oversized network is protected against overfitting with **early stopping** (patience 8, best weights restored; training stopped at epoch 28, best at epoch 20) and **L2 regularization** (`weight_decay = 1e-3`). The resulting train-test accuracy gap is only 0.95 percentage points.

**Training curves:**

![Small network](figures/nn_history_small.png)
![Good network](figures/nn_history_good.png)
![Large network](figures/nn_history_large_protected.png)

| Validation loss of all architectures | Effect of the activation function |
|---|---|
| ![Val loss comparison](figures/nn_val_loss_comparison.png) | ![Activation sweep](figures/nn_activation_sweep.png) |

**Confusion matrices (test set):**

| Small `(2,)` | Good `(16, 8)` | Large `(256, 256, 256)` |
|---|---|---|
| ![](figures/nn_confusion_nn_small__2___tanh.png) | ![](figures/nn_confusion_nn_good__16_8__leaky_relu.png) | ![](figures/nn_confusion_nn_large__256_256_256____early_stop___l2.png) |

## Results

All metrics are measured on the same independent test set (13,995 samples, stratified 80/20 split).

| Method | Accuracy | Balanced accuracy | Precision | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Linear classifier (LDA + desired output) | 72.05% | 72.05% | 75.20% | 65.77% | **78.33%** |
| Decision tree (depth = 5) | 72.78% | 72.78% | 75.28% | 67.80% | 77.76% |
| NN small `(2,)` tanh | 72.54% | 72.54% | 74.93% | 67.70% | 77.37% |
| NN good `(16, 8)` Leaky ReLU | 73.04% | 73.04% | 74.63% | **69.77%** | 76.30% |
| NN large `(256, 256, 256)` + early stopping + L2 | **73.05%** | **73.05%** | **75.41%** | 68.36% | 77.73% |

### Accuracy vs. balanced accuracy

![Accuracy and balanced accuracy of all methods](figures/comparison_accuracy_balanced.png)

Accuracy and balanced accuracy are identical (up to rounding) for every method, and that is expected here. Balanced accuracy is the plain average of sensitivity and specificity, while ordinary accuracy is their average **weighted by the class proportions**. The dataset is almost perfectly balanced (49.98% vs. 50.02%), and the stratified split keeps that ratio in the test set (7,001 healthy vs. 6,994 sick patients), so both weights are practically 0.5 and the two metrics collapse into the same number. This also means plain accuracy is not misleading on this dataset; on an imbalanced dataset the two would diverge and balanced accuracy would be the more honest metric.

### All confusion matrices

![All confusion matrices](figures/all_confusion_matrices.png)

### Conclusion

All methods land in a narrow 72-73% accuracy band, which suggests the limit comes from the data rather than the model: the available features (mostly blood pressure and age) simply do not separate the classes much better. The neural networks are marginally the best, and the `(16, 8)` network has the highest sensitivity, which matters most in a screening setting where missed patients are costly. The decision tree reaches almost the same performance while staying fully interpretable, and the linear classifier on a single LDA dimension is the simplest and fastest option at only ~1 percentage point lower accuracy.

## Repository structure

```
├── Project.ipynb                            # full analysis notebook
├── 14_cardiovascular_disease_dataset.csv    # dataset
├── figures/                                 # all plots saved by the notebook
├── requirements.txt
└── README.md
```
## Author

**Rastko Lazarevic**
