
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


print("Loading models...")


# LOAD MODELS
speech_model = load_model(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/speech_model.h5"
)

text_model = load_model(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/text_model.h5"
)


# LOAD TEST DATA
X_speech = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/X_test.npy"
)

y_speech = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/y_test.npy"
)

X_text = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/X_test.npy"
)

y_text = np.load(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/y_test.npy"
)

print("Testing fusion model...")


# PREDICTIONS
speech_pred = speech_model.predict(X_speech)
text_pred = text_model.predict(X_text)


# SAME SIZE
min_size = min(
    len(speech_pred),
    len(text_pred)
)

speech_pred = speech_pred[:min_size]
text_pred = text_pred[:min_size]

y_true = np.argmax(
    y_speech[:min_size],
    axis=1
)


# FUSION
fusion_pred = (
    speech_pred + text_pred
) / 2

y_pred = np.argmax(
    fusion_pred,
    axis=1
)


# ACCURACY
accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\nFusion Accuracy:", accuracy)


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
    "Fusion Emotion Recognition Confusion Matrix",
    fontsize=16,
    fontweight='bold'
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")

plt.xticks(rotation=30)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/Results/plots/fusion_confusion_matrix.png",
dpi=300
)

plt.show()

print("\nFusion testing completed!")
