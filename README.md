# Speech Emotion Recognition (CNN-LSTM)

A hybrid **CNN-LSTM** deep learning model for classifying emotions from speech audio, built with Keras/TensorFlow. The project also evaluates how well a model trained on one dataset generalizes to a different, unseen dataset — a step often skipped, but critical for understanding real-world model robustness.

## Overview

Speech emotion recognition is a key component of human-computer interaction systems, useful in applications like virtual agents, sentiment analysis, and affective computing. This project trains a hybrid CNN-LSTM architecture to classify speech into 7 emotion categories using the **Toronto Emotional Speech Set (TESS)** dataset, then tests the model's generalization on the **Surrey Audio-Visual Expressed Emotion (SAVEE)** dataset.

## Datasets

- **[TESS](https://tspace.library.utoronto.ca/handle/1807/24487)** — 2,800 audio samples across 7 emotions (angry, disgust, fear, happy, neutral, pleasant surprise, sad), recorded by 2 speakers (1 male, 1 female).
- **[SAVEE](http://kahlan.eps.surrey.ac.uk/savee/)** — used as an out-of-distribution test set to evaluate cross-dataset generalization.

## Approach

1. **Preprocessing** — Audio loaded with `librosa`; Mel-Frequency Cepstral Coefficients (MFCCs) extracted as the primary feature representation. Mel spectrograms, chroma features, and waveforms were also visualized during exploratory analysis.
2. **Model Architecture** — A 9-layer Sequential Keras model:
   - Conv1D → MaxPooling1D → LSTM → Dropout → Dense (× 3) → Dropout → Softmax output (7 classes)
3. **Training** — 50 epochs, batch size 64, 70/30 train-test split.
4. **Cross-Dataset Evaluation** — The TESS-trained model was tested directly on SAVEE (no retraining) to assess generalization. A second, lighter CNN (no LSTM) was then trained directly on SAVEE for comparison.

## Results

| Model | Trained On | Tested On | Accuracy |
|---|---|---|---|
| CNN-LSTM | TESS | TESS (held-out) | **99.3%** |
| CNN-LSTM | TESS | SAVEE (unseen) | Significant drop — poor generalization |
| CNN (no LSTM) | SAVEE | SAVEE (held-out) | **66.7%** |

**Key finding:** despite near-perfect accuracy on TESS, the model failed to generalize to SAVEE without retraining — largely due to TESS's limited speaker diversity (only 2 speakers) and clean, studio-quality recordings, which don't reflect the variability of real-world speech. Retraining on SAVEE directly yielded more realistic, lower accuracy, underscoring the gap between in-distribution and cross-dataset performance in speech emotion recognition.

## Tech Stack

`Python` · `TensorFlow / Keras` · `librosa` · `scikit-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn`

## Future Work

- Incorporate additional datasets (e.g., RAVDESS) for more robust, generalizable training
- Explore data augmentation (pitch shift, noise injection) to improve cross-dataset robustness
- Experiment with transformer-based audio models
- Add batch normalization and deeper convolutional blocks
