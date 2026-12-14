# QuickDraw Sketch Classifier

Classifies hand-drawn sketches from Google's
[Quick, Draw!](https://quickdraw.withgoogle.com/data) dataset into 10 categories,
and compares a convolutional neural network against classical models (SVM and
logistic regression) on the same task. Includes an in-notebook drawing canvas
for live predictions.

## Results

| Model | Accuracy | Train time |
|---|---|---|
| **CNN V2** | **92.10%** (test) | about 27 min, 20 epochs |
| SVM, polynomial kernel | 84.10% (validation) | 33 s |
| SVM, RBF kernel | 83.75% (validation) | 26 s |
| Logistic regression | 77.88% (validation) | 98 s |
| SVM, sigmoid kernel | 69.19% (validation) | 23 s |
| SVM, linear kernel | 69.08% (validation) | 26 s |

The classical models were trained on a subset of the data for speed, so their
numbers are validation accuracy rather than held-out test accuracy.

The CNN's main confusion is between **cat and dog**; star, house and sun are the
easiest classes.

## Data

10 classes (cat, dog, car, tree, sun, bicycle, house, star, cloud, apple),
20,000 sketches per class, 28×28 grayscale, split 80/10/10 into
train/validation/test.

## Models

Four CNN variants were compared:

| Variant | Architecture |
|---|---|
| V1 | Conv(32) → Pool → Conv(64) → Pool → Dense(128) |
| **V2 (best)** | Conv(32) → Pool → Dense(128) |
| V3 | Conv(32) → Pool → Conv(64) → Dense(128) |
| V4 | Conv(32) → Pool → Conv(64) → Pool → Dense(64) |

Classical baselines: SVM with linear, RBF, polynomial and sigmoid kernels, and
multinomial logistic regression on flattened pixels.

## Evaluation

Beyond accuracy, the notebook runs six checks on the CNN:

1. Predictions on random test samples
2. Per-class accuracy
3. Confidence distribution
4. Most common misclassifications
5. Per-class example predictions
6. Robustness to added noise

## Run it

```bash
pip install -r requirements.txt
jupyter notebook ML_Project.ipynb
```

It also runs on Google Colab. The dataset downloads automatically on first run.

## Stack

TensorFlow/Keras, scikit-learn, NumPy, pandas, Matplotlib, Seaborn, OpenCV,
ipycanvas

## Team

Md. Jawwaad Sheriff and Lakshya Mehta, PES University
