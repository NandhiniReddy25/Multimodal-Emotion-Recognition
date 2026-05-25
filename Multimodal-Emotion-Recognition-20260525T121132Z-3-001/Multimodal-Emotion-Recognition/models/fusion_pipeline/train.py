
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score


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


print("Fusion started...")


# PREDICTIONS
speech_pred = speech_model.predict(
    X_speech
)

text_pred = text_model.predict(
    X_text
)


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


# LATE FUSION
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


# ACCURACY GRAPH
models = [
    "Speech",
    "Text",
    "Fusion"
]

accuracies = [
    99.82,
    100,
    accuracy * 100
]


plt.figure(figsize=(8,6))

bars = plt.bar(
    models,
    accuracies
)

plt.title(
    "Fusion Accuracy Comparison",
    fontsize=16,
    fontweight='bold'
)

plt.ylabel("Accuracy (%)")
plt.ylim(95,101)

plt.grid(axis='y')


for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{height:.2f}%",
        ha='center'
    )


plt.savefig(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/Results/plots/fusion_accuracy.png",
dpi=300
)

plt.show()

print("\nFusion training completed!")
