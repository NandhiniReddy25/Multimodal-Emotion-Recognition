
import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


# DATASET PATH
DATASET_PATH = "/content/drive/MyDrive/archive (3)/TESS Toronto emotional speech set data"


# FEATURE EXTRACTION
def extract_features(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=22050
    )

    # trim silence
    audio, _ = librosa.effects.trim(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    mfcc = mfcc.T

    max_len = 200

    if len(mfcc) < max_len:

        mfcc = np.pad(
            mfcc,
            ((0, max_len - len(mfcc)), (0, 0)),
            mode='constant'
        )

    else:
        mfcc = mfcc[:max_len]

    return mfcc


X = []
y = []

print("Reading files...")


for emotion_folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(
        DATASET_PATH,
        emotion_folder
    )

    # skip non-folders
    if not os.path.isdir(folder_path):
        continue

    # skip duplicate nested folder
    if emotion_folder == "TESS Toronto emotional speech set data":
        continue

    print("Processing:", emotion_folder)

    for file in os.listdir(folder_path):

        if file.endswith(".wav"):

            file_path = os.path.join(
                folder_path,
                file
            )

            try:

                feature = extract_features(
                    file_path
                )

                # FIXED emotion extraction
                emotion = emotion_folder.lower()

                if "angry" in emotion:
                    emotion = "angry"

                elif "fear" in emotion:
                    emotion = "fear"

                elif "happy" in emotion:
                    emotion = "happy"

                elif "sad" in emotion:
                    emotion = "sad"

                elif "neutral" in emotion:
                    emotion = "neutral"

                elif "disgust" in emotion:
                    emotion = "disgust"

                elif "pleasant" in emotion:
                    emotion = "pleasant_surprise"

                else:
                    continue

                X.append(feature)
                y.append(emotion)

            except Exception as e:
                print("Skipped:", file)


print("\nFiles processed:", len(X))


# convert to numpy
X = np.array(X)

# encode labels
encoder = LabelEncoder()

y = encoder.fit_transform(y)

num_classes = len(
    np.unique(y)
)

y = to_categorical(
    y,
    num_classes=num_classes
)


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# SAVE TEST DATA
np.save(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/X_test.npy",
X_test
)

np.save(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/y_test.npy",
y_test
)


# MODEL
model = Sequential([

    Conv1D(
        64,
        kernel_size=3,
        activation='relu',
        input_shape=(200,40)
    ),

    MaxPooling1D(2),

    Bidirectional(
        LSTM(
            128,
            return_sequences=True
        )
    ),

    Dropout(0.3),

    Bidirectional(
        LSTM(64)
    ),

    Dense(
        128,
        activation='relu'
    ),

    Dense(
        num_classes,
        activation='softmax'
    )
])


model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)


print("\nTraining started...")


history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    callbacks=[early_stop]
)


# SAVE MODEL
model.save(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/speech_pipeline/speech_model.h5"
)

print("\nModel saved successfully!")


# SAVE ACCURACY PLOT
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title("Speech Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend([
    "Train",
    "Validation"
])

plt.savefig(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/Results/plots/speech_accuracy.png"
)

print("Training completed!")
