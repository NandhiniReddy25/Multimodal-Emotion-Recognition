
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# LOAD MODEL
model = load_model(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/text_model.h5"
)

# LOAD TEST DATA
X_test = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/X_test.npy"
)

y_test = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/y_test.npy"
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


# REPORT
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


emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Pleasant\nSurprise",
    "Sad"
]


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
    "Text Emotion Recognition Confusion Matrix",
    fontsize=16,
    fontweight='bold'
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")

plt.xticks(rotation=30)
plt.yticks(rotation=0)

plt.tight_layout()


# SAVE IMAGE
plt.savefig(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/Results/plots/text_confusion_matrix.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()
