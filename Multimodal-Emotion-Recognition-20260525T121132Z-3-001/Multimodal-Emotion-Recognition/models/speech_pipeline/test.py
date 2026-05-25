
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# LOAD MODEL
model = load_model(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/speech_model.h5"
)

# LOAD TEST DATA
X_test = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/X_test.npy"
)

y_test = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/y_test.npy"
)

print("Testing started...")


# PREDICTIONS
predictions = model.predict(X_test)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = np.argmax(
    y_test,
    axis=1
)


# ACCURACY
accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\nAccuracy:", accuracy)


# CLASSIFICATION REPORT
print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred
    )
)


# CONFUSION MATRIX
cm = confusion_matrix(
    y_true,
    y_pred
)


# EMOTION LABELS
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Pleasant\nSurprise",
    "Sad"
]


# PLOT
plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    linewidths=1,
    linecolor='black',
    xticklabels=emotion_labels,
    yticklabels=emotion_labels
)

plt.title(
    "Speech Emotion Recognition Confusion Matrix",
    fontsize=16,
    fontweight='bold'
)

plt.xlabel(
    "Predicted Emotion",
    fontsize=12
)

plt.ylabel(
    "Actual Emotion",
    fontsize=12
)

plt.xticks(rotation=30)
plt.yticks(rotation=0)

plt.tight_layout()


# SAVE IMAGE
plt.savefig(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/Results/plots/confusion_matrix.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()
