# Human Activity Recognition Using RNN, LSTM & GRU

A deep learning project for recognizing human physical activities from wearable motion-sensor data using recurrent neural networks (RNNs), Long Short-Term Memory (LSTM), and Gated Recurrent Unit (GRU) architectures.

## Overview

This project focuses on classifying human activities using accelerometer and gyroscope readings collected from a wearable sensor.

Each data sample represents a **6.4-second recording** containing 128 time steps, sampled at 20 Hz. Every time step contains six sensor measurements:

- Acceleration along the X, Y, and Z axes.
- Angular velocity along the X, Y, and Z axes.

The objective is to train a recurrent neural network from scratch to recognize one of six activities.

## Activities

The model predicts one of the following six classes:

| Class | Activity |
|---|---|
| 0–5 | Activity labels are defined in `classes.csv`. |

The six activities are:

1. Walking
2. Stairs
3. Running
4. Sitting
5. Standing
6. Lying

## Dataset

The competition provides three main datasets:

| File | Number of rows | Description |
|---|---:|---|
| `train.csv` | 11,273 | Training data with activity labels |
| `test.csv` | 3,749 | Unlabelled data for prediction |
| `sample_submission.csv` | 3,749 | Example submission format |
| `classes.csv` | 6 | Mapping between class numbers and activity names |

### Data dimensions

Each recording contains:

- **128 time steps**
- **6 sensor channels**
- **768 signal values**
- **6.4 seconds of sensor data**

The six sensor channels are:

| Channel | Description |
|---|---|
| `acc_x` | X-axis acceleration |
| `acc_y` | Y-axis acceleration |
| `acc_z` | Z-axis acceleration |
| `gyr_x` | X-axis angular velocity |
| `gyr_y` | Y-axis angular velocity |
| `gyr_z` | Z-axis angular velocity |

The 768 signal columns are organized by channel, with 128 consecutive time-step values for each channel.

The model input must therefore be reshaped into:

```python
(batch_size, 128, 6)
```

This represents a batch of sequences, each containing 128 time steps and 6 features per time step.

## Model Architecture

The competition requires predictions to come from recurrent neural networks trained from scratch.

Allowed architectures include:

- Recurrent Neural Networks (RNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Units (GRU)
- Bidirectional recurrent networks
- Stacked recurrent networks

Additional permitted layers include:

- Fully connected (`Linear`) layers
- Dropout
- Embedding
- Normalization layers
- Temporal mean or max pooling

The project can experiment with different recurrent architectures to improve classification performance.

## Competition Rules

The model must follow these restrictions:

**Allowed:**
- RNN, LSTM, and GRU architectures.
- Bidirectional and stacked recurrent layers.
- Dropout and normalization.
- Data augmentation.
- Class weighting.
- Ensembles of recurrent models.

**Not allowed:**
- CNNs and convolutional layers.
- Transformers and attention mechanisms.
- Random Forest, XGBoost, SVM, or other traditional machine learning models.
- K-nearest neighbors.
- Hand-crafted window-level features such as FFT features and summary statistics.
- Pretrained model weights.
- External datasets.
- Training on the test dataset.

All models must be trained from scratch using the provided training data.

## Evaluation Metric

The competition uses **Macro F1 Score** as its evaluation metric.

Macro F1 calculates the F1 score independently for each of the six activity classes and then takes the average.

\[
Macro\ F1 = \frac{1}{6}\sum_{i=1}^{6} F1_i
\]

This metric gives equal importance to every activity class, including less frequently represented activities.

Implementation:

```python
from sklearn.metrics import f1_score

score = f1_score(
    y_true,
    y_pred,
    average="macro"
)

print("Macro F1 Score:", score)
```

## Project Workflow

1. Load the training and test datasets.
2. Explore the sensor readings and target distribution.
3. Separate labels and sensor measurements.
4. Reshape the 768 signal columns into sequences of shape `(128, 6)`.
5. Apply suitable preprocessing and normalization.
6. Split the training data into training and validation sets.
7. Build an RNN, LSTM, or GRU model using PyTorch.
8. Train the model from scratch.
9. Evaluate performance using validation Macro F1.
10. Generate predictions for the test dataset.
11. Create the final submission CSV.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Expected Submission Format

The final submission must contain exactly 3,749 predictions and two columns: `id` and `label`.

```csv
id,label
test_00001,0
test_00002,3
test_00003,5
```

The IDs must remain in the same order as `test.csv`, and labels must be integers from 0 to 5.

## Competition Timeline

| Event | Date |
|---|---|
| Competition started | December 11, 2026 |
| Final submission deadline | December 14, 2026 |

**Competition type:** Individual  
**Daily submission limit:** 5  
**Evaluation:** Macro F1 Score

## Objective

The main objective is to build an effective recurrent neural network capable of learning temporal patterns from accelerometer and gyroscope signals and accurately distinguishing between six human activities.

The project explores sequence modelling with RNN, LSTM, and GRU architectures while following the competition's model restrictions.

---

**Note:** Model architecture details, training configurations, hyperparameters, validation scores, and final competition results can be added here once experiments are completed.
