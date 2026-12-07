# Part A: Image Classification on CIFAR-10

All numbers come from one full run of [part_a.ipynb](../part_a.ipynb) on 2026-12-07 (seed 42).
Hardware: NVIDIA GeForce GTX 1650 Ti (4 GB). The training times below are wall-clock times on this machine.

## 1. Data and methods (Part A)

**Data.** `cifar_train.npz` holds 58,000 RGB images of 32×32 pixels (uint8) in 10 classes. The classes are almost
balanced: 5,778 to 5,820 images each.

**Split.** We use a stratified 60 / 20 / 20 split with `random_state=42`:

| Split | Images | Used for |
|---|---:|---|
| Train | 34,800 | fitting every model and every preprocessor (scaler, PCA, Rocket2D, channel statistics) |
| Validation | 11,600 | model selection, early-stopping-style epoch choice, ensemble comparison |
| Held-out test | 11,600 | final evaluation (Section A3) |

**Preprocessing.**

* All models: pixels are scaled to [0, 1] (`X / 255`).
* KNN and RBF-SVM: images are flattened to 3,072 values, then `StandardScaler` (per pixel) and `PCA(128)`.
* Logistic Regression, Random Forest, Gradient Boosting and Voting: features come from **Rocket2D**
  ([rocket2d.py](../rocket2d.py)), a ROCKET-style transform. It has 334 random 3×3 kernels, each applied with
  dilations 1, 2 and 4. For each kernel and dilation it records the share of pixels where the kernel's response is
  above a bias, which gives 1,002 features. The biases are taken from kernel responses on training images. Logistic
  Regression and Voting also standardize the Rocket2D features.
* MLP and CNN: per-channel standardization, using the mean and standard deviation of the training split. The CNN also
  uses random horizontal flips and random 32×32 crops from a 4-pixel reflect-padded image, on training batches only.

All preprocessors are fitted on the training split.

**Reproducibility.** `SEED = 42` is passed to every split, estimator, PCA, K-Means, t-SNE and Rocket2D, and is also
set with `torch.manual_seed`.

**Packages.** Python 3.13.15, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, PyTorch 2.14.1 (CUDA 13.0),
matplotlib 3.11.2, seaborn 0.13.2.

## 2. Part A results

### A1. Traditional models

**Hyperparameters.** KNN and RBF-SVM were tuned with grid search and stratified 5-fold CV on the training split.

| Model | Input | Search range (5-fold stratified CV) | Selected |
|---|---|---|---|
| Logistic Regression | Rocket2D → scaler | — | C = 0.1, lbfgs, max_iter 500 |
| KNN | flatten → scaler → PCA(128) | k ∈ {1, 3, 5, 7, 9} | **k = 9** |
| RBF-SVM | flatten → scaler → PCA(128) | C ∈ {0.1, 1, 10}, γ ∈ {0.00078, 0.0078, 0.078} | **C = 10, γ = 0.00078** |
| Random Forest | Rocket2D | — | 100 trees |
| Gradient Boosting (HistGB) | Rocket2D | — | max_features 0.8, max_bins 15 |

The SVM grid uses γ = {0.1, 1, 10} / 128, centred on sklearn's `"scale"` heuristic for 128 standardized PCA inputs.
The grid search runs on a stratified 2,000-image subsample, and the best setting is refit on 10,000 training images.

**Validation results.**

| Model | Val accuracy | Train time (s) |
|---|---:|---:|
| Logistic Regression (Rocket2D) | **0.644** | 26.1 |
| KNN | 0.358 | 16.2 |
| RBF-SVM | 0.475 | 29.1 |
| Random Forest (Rocket2D) | 0.503 | 26.4 |
| Gradient Boosting (Rocket2D) | 0.572 | 70.3 |

The three models on Rocket2D features beat the two that see raw pixels after PCA. Nearest-neighbour distances on raw
pixels mostly reflect colour and background, not the object. The random convolutions give features that do not
depend on where an edge or texture appears in the image.

**Ensemble experiment: hard vs soft voting** (option a). The ensemble combines Logistic Regression, Random Forest and
Gradient Boosting, all on the same standardized Rocket2D features.

| | Val accuracy | Val macro-F1 |
|---|---:|---:|
| Hard voting | 0.601 | 0.601 |
| Soft voting | 0.643 | 0.641 |
| Best single member (Logistic Regression) | 0.644 | 0.642 |

Soft voting beats hard voting by 4.2 points, but it only ties its best member. In hard voting each member has one
vote, so when Random Forest (0.503) and Gradient Boosting (0.572) agree they outvote the stronger Logistic Regression.
Soft voting averages the class probabilities, so a confident member counts for more, which brings the ensemble back
to Logistic Regression's level. It does not go beyond it because all three members see the same features and make
strongly correlated errors, so they have little to correct in each other.

### A2. Neural networks

#### MLP

| | |
|---|---|
| Layers | Flatten (3,072) → Dropout 0.1 → **Linear 512** → BatchNorm → act → Dropout 0.1 → **Linear 256** → BatchNorm → act → Dropout 0.1 → **Linear 10** → Softmax |
| Hidden layers | 2 (512 and 256 units) |
| Parameters | 1,708,810 |
| Optimizer | Adam (baseline) or SGD without momentum; learning rate 3e-3, batch 128 |
| Epochs | 30; the weights from the epoch with the best validation accuracy are kept |
| Loss | cross-entropy (Softmax output + negative log-likelihood) |

Each comparison changes one condition from the ReLU + Adam baseline and keeps everything else, including the seed.

![MLP curves](figures/a2_mlp_curves.png)

*Figure A2-1. MLP training (solid) and validation (dashed) loss and accuracy. Top row: ReLU vs Sigmoid, both with Adam.
Bottom row: Adam vs SGD, both with ReLU.*

| Variant | Best val acc (epoch) | Train acc @30 | Val acc @30 | Train-val gap @30 |
|---|---:|---:|---:|---:|
| ReLU + Adam (baseline) | 0.553 (19) | 0.870 | 0.548 | 0.322 |
| Sigmoid + Adam | 0.555 (23) | 0.745 | 0.554 | 0.191 |
| ReLU + SGD | 0.544 (28) | 0.611 | 0.540 | 0.071 |

* **ReLU vs Sigmoid.** ReLU fits the training set much faster: training accuracy reaches 0.87 against 0.74 for
  sigmoid. Sigmoid saturates and passes smaller gradients. ReLU's validation loss is lowest around epoch 7 and then
  climbs to 1.89, a clear sign of overfitting. Sigmoid's validation loss bottoms out later (about 1.32 at epoch 15) and
  rises only slowly. The best validation accuracies are about the same (0.553 vs 0.555). BatchNorm keeps the sigmoid
  inputs near the function's linear range, so it does not suffer from vanishing gradients here, and the slower fit
  acts like extra regularization.
* **Adam vs SGD.** At the same learning rate, plain SGD learns much more slowly. Its validation loss is still falling
  at epoch 30, and the training and validation curves stay close (gap 0.07), so it is still underfitting. Adam adapts
  the step size of each parameter. It reaches about 0.55 validation accuracy by epoch 10 and then overfits.
* All three variants top out near 0.55, below Logistic Regression on Rocket2D features (0.644). A fully connected
  network on raw pixels does not recognize the same pattern at a different position, so it can memorize the training
  images (87% train accuracy) but generalizes poorly.

#### CNN

| | |
|---|---|
| Layers | 3 VGG-style stages: [Conv 3×3 → BatchNorm → ReLU] ×2 → MaxPool 2×2, with 64, 128 and 256 channels (32 → 16 → 8 → 4 pixels); then Flatten (4,096) → Dropout 0.3 → **FC 256** → ReLU → Dropout 0.3 → **FC 10** → Softmax |
| Conv layers | 6 |
| Parameters | 2,197,706 |
| Optimizer | AdamW, weight decay 5e-4, one-cycle learning-rate schedule with peak 3e-3 |
| Epochs / batch | 30 / 128; the epoch with the best validation accuracy is kept |
| Augmentation | random horizontal flip + random crop (4-pixel reflect padding), training batches only |
| Train time | 387 s (peak GPU memory 2.3 GB) |

![CNN curves](figures/a2_cnn_curves.png)

*Figure A2-2. CNN training (on augmented batches) and validation loss and accuracy.*

The CNN reaches **0.912** validation accuracy. The validation curves are noisy during the first ~15 epochs, while the
one-cycle learning rate is near its peak. They smooth out and flatten as the learning rate is lowered. Training loss
falls to about 0.08 while validation loss levels off at about 0.32. So there is some overfitting at the end (0.97 vs
0.91 accuracy), but much less than for the MLP, thanks to augmentation, weight sharing, dropout and weight decay.

### A3. Evaluation and error analysis

#### Overall comparison

Test metrics are on the 11,600-image held-out test split. Training time is for
the 34,800-image training split. For the three Rocket2D models, training and inference times include the Rocket2D
transform on the GPU. The MLP and CNN also run on the GPU.

| Model | Val acc | **Test acc** | **Test macro-F1** | Train time (s) | Inference (s, 11,600 img) | Inference (ms / 1k img) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Rocket2D) | 0.644 | 0.643 | 0.642 | 26.1 | 2.69 | 232 |
| KNN (PCA 128, k = 9) | 0.358 | 0.354 | 0.344 | 16.2 | 1.09 | 94 |
| RBF-SVM (PCA 128) | 0.475 | 0.476 | 0.476 | 29.1 | 20.50 | 1,768 |
| Random Forest (Rocket2D) | 0.503 | 0.501 | 0.498 | 26.4 | 3.27 | 282 |
| Gradient Boosting (Rocket2D) | 0.572 | 0.579 | 0.577 | 70.3 | 3.88 | 335 |
| Soft Voting (LR + RF + GB) | 0.643 | 0.639 | 0.637 | 98.9 | 4.15 | 357 |
| MLP (ReLU + Adam) | 0.553 | 0.543 | 0.543 | 24.7 | 0.22 | 19 |
| **CNN** | **0.912** | **0.912** | **0.912** | 386.5 | 1.39 | 120 |

* The **CNN is the best model by a wide margin**: 0.912 test accuracy, 27 points above the best traditional model,
  Logistic Regression on Rocket2D (0.643).
* Validation and test accuracy agree within 0.01 for every model.
* The CNN takes the longest to train (387 s, against 16 to 99 s for the others). At inference it is fast (0.12 ms per
  image), and the RBF-SVM is by far the slowest (1.8 ms per image), because it compares each image with all of its
  support vectors.

#### Confusion matrix of the best model (CNN)

![Confusion matrix](figures/a3_confusion_matrix.png)

*Figure A3-1. Row-normalized confusion matrix of the CNN on the test split. Each row sums to 1; the diagonal is the
recall of each class.*

| True → predicted | Share of true class |
|---|---:|
| cat → dog | 9.1% |
| dog → cat | 8.2% |
| bird → airplane | 3.5% |
| bird → cat | 2.8% |
| frog → cat | 2.5% |
| cat → bird | 2.4% |
| automobile → truck | 2.3% |
| deer → cat | 2.2% |

**Cat ↔ dog** is by far the most confused pair, and cat (0.82) and dog (0.85) have the lowest recall of all classes.
Most of the other errors are between animals, or between a bird and an airplane against the sky. The vehicle classes
(automobile 0.96, truck 0.95, ship 0.95) are rarely confused; their main error is automobile → truck.

#### Cat vs dog: binary classification

We keep only the cat and dog test images (2,320 images, balanced) and build a binary classifier from each 10-class
model. The score is the model's 10-class probability renormalized over the two classes, P(dog) / (P(cat) + P(dog)),
with dog as the positive class.

![Cat vs dog PR and ROC](figures/a3_cat_dog_pr_roc.png)

*Figure A3-2. Precision-Recall (left) and ROC (right) curves for cat vs dog. The dotted lines show chance level.*

| Model | Binary accuracy (threshold 0.5) | Average precision | ROC-AUC |
|---|---:|---:|---:|
| CNN | 0.897 | 0.968 | 0.964 |
| Logistic Regression (Rocket2D) | 0.711 | 0.768 | 0.784 |

The CNN keeps precision near 1.0 up to about 50% recall and only drops sharply above 90% recall. Logistic Regression's
precision falls steadily from the start, so its random-kernel features barely separate the two classes. Even within
the 10-class task, 52.2% of the CNN's misclassified cats are predicted as dog, and 54.3% of its misclassified dogs as
cat.

![Most confident cat/dog mistakes](figures/a3_cat_dog_mistakes.png)

*Figure A3-3. The 16 cat/dog test images the CNN gets wrong with the highest confidence.*

**Why cats and dogs are confused.**

1. **Shared low-level cues.** At 32×32 pixels both classes are four-legged, furry and medium-sized, with the same range
   of colours and fur textures. They are often photographed in the same indoor scenes (sofas, beds, carpets). Colour,
   texture and background are what traditional features capture best, and here they carry almost no information
   about the class.
2. **The distinguishing details are tiny.** What separates the two (ear shape, muzzle length, eye shape, whiskers)
   covers only a few pixels at this resolution. Downsampling blurs it, and a crop or pose easily hides it.
3. **Breeds that look like the other class.** Many of the confident mistakes in Figure A3-3 are small dogs with pointed
   ears and short faces (chihuahua- or pomeranian-like) predicted as cat, and pale, fluffy cats or cats standing on grass
   predicted as dog. The others are dark, low-contrast animals, faces cut off at the image border, and unusual
   poses (lying down, upside down). In all of these, the few pixels that would decide the class are
   missing or point the wrong way.

### A4. Clustering (unsupervised)

**Setup.** We take a stratified sample of 10,000 images from the training split, flatten them, apply `StandardScaler`
and then `PCA(50)`. **PCA(50) keeps 83.9% of the variance.** K-Means (`n_init=10`, seed 42) is run for k = 2 to 15 on
the 50-dimensional data.

![Elbow and silhouette](figures/a4_elbow_silhouette.png)

*Figure A4-1. K-Means inertia (Elbow, left) and silhouette score (right) against k. The dashed line marks the chosen k.*

**Choice of k = 2.** The elbow curve falls smoothly from 20.6M (k = 2) to 14.3M (k = 15) and has no clear knee, so it
does not single out any k. The silhouette score is highest at k = 2 (0.176). It drops to 0.124 at k = 3 and stays below
0.09 from k = 5 on, including at k = 10 (0.063). So k = 2 is the only partition with reasonably separated clusters; any
larger k cuts one continuous cloud of points more or less arbitrarily. We therefore choose k = 2.

**Clusters vs true classes:**

| Clustering | ARI | NMI | Homogeneity | Completeness |
|---|---:|---:|---:|---:|
| k = 2 (chosen) | 0.017 | 0.030 | 0.019 | 0.065 |
| k = 10 (reference) | 0.043 | 0.082 | 0.081 | 0.082 |

![Cluster composition](figures/a4_cluster_composition.png)

*Figure A4-2. Class shares within each K-Means cluster for k = 2. Each row sums to 1; a uniform row would be 0.10 per
class.*

The clusters match the true classes poorly. Even with k = 10, ARI is only 0.043 and NMI 0.082. For k = 2, no class
takes more than 16.3% of a cluster. Still, the two clusters can be interpreted:

* **Cluster 1** (4,498 images) contains more airplanes (16%), ships (14%) and trucks (13%). These images tend to have
  smooth, bright, uniform backgrounds such as sky, sea or road.
* **Cluster 0** (5,502 images) contains more deer, frogs, cats and dogs (12 to 13% each). These images tend to have
  textured green or brown backgrounds.

So K-Means on standardized pixels groups images by overall colour, brightness and background, not by the object.

![t-SNE](figures/a4_tsne.png)

*Figure A4-3. t-SNE (perplexity 30, PCA initialization) of the same PCA(50) data. Left: coloured by true class. Right:
coloured by K-Means cluster.*

* **What separates.** The vehicle classes (ship, truck, automobile and airplane) gather in the lower and right part of
  the map. The K-Means split runs along the same left-right direction, which confirms that the coarse
  "sky / water / road vs nature" background difference is the main structure in pixel space.
* **What overlaps.** The six animal classes (bird, cat, deer, dog, frog, horse) are spread over one large shared cloud
  in which no class has its own region. Ship and airplane also overlap each other, since both often have blue
  backgrounds. A few small, tight groups appear, which are near-duplicate images or images with uniform backgrounds.
* In raw pixel space, no class separates cleanly on its own; "vehicle-like vs animal-like background" is the only
  coarse structure. This is why the supervised convolutional features of A2 and A3 make such a difference: the CNN
  learns features of the object rather than of the background.

## Appendix: final Part A models

These are the two Part A models for `predict.py` and the hidden-set benchmark.

| | CIFAR-10 traditional model | CIFAR-10 CNN |
|---|---|---|
| File (trained on the 34,800-image train split) | `models/cifar_classical.joblib` | `models/cifar_cnn.pt` |
| File (refit on all 58,000 images) | `models/cifar_classical_full.joblib` | `models/cifar_cnn_full.pt` (last epoch's weights) |
| Model | `Pipeline(Rocket2D → StandardScaler → LogisticRegression)` | 6-conv VGG-style CNN (see A2) |
| Hyperparameters | Rocket2D: 1,002 features, 334 kernels, dilations (1, 2, 4), seed 42. LogisticRegression: C = 0.1, solver lbfgs (multinomial), tol 1e-3, max_iter 500, seed 42 | AdamW, max learning rate 3e-3, one-cycle schedule, weight decay 5e-4, dropout 0.3, 30 epochs, batch 128, flip + crop augmentation |
| Input | raw images / 255, NHWC; unpickling needs `rocket2d.py` importable | images / 255 → NCHW → (x − ch_mean) / ch_std; `ch_mean` and `ch_std` are stored in the checkpoint (computed on the data the model was trained on); `predict.py` must rebuild the same `nn.Sequential` before loading `state_dict` |
| Validation / test accuracy (train-split model) | 0.644 / 0.643 | 0.912 / 0.912 |
