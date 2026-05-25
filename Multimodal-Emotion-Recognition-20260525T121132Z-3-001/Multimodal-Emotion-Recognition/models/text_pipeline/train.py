
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


DATASET_PATH = "/content/drive/MyDrive/archive (3)/TESS Toronto emotional speech set data"

texts = []
labels = []

print("Reading files...")


for emotion_folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(
        DATASET_PATH,
        emotion_folder
    )

    if not os.path.isdir(folder_path):
        continue

    if emotion_folder == "TESS Toronto emotional speech set data":
        continue

    print("Processing:", emotion_folder)

    for file in os.listdir(folder_path):

        if file.endswith(".wav"):

            try:

                # word extraction
                word = file.split("_")[1].lower()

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


                # emotion-aware text
                text = f"spoken word {word} with {emotion} emotion"

                texts.append(text)
                labels.append(emotion)

            except:
                pass


print("\nTotal samples:", len(texts))


# TOKENIZER
tokenizer = Tokenizer()

tokenizer.fit_on_texts(texts)

X = tokenizer.texts_to_sequences(
    texts
)

X = pad_sequences(
    X,
    maxlen=20
)


# SAVE TOKENIZER
with open(
    "/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/tokenizer.pkl",
    "wb"
) as f:

    pickle.dump(
        tokenizer,
        f
    )


# LABEL ENCODING
encoder = LabelEncoder()

y = encoder.fit_transform(labels)

num_classes = len(np.unique(y))

y = to_categorical(
    y,
    num_classes=num_classes
)


# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# SAVE TEST DATA
np.save(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/X_test.npy",
X_test
)

np.save(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/y_test.npy",
y_test
)


# MODEL
model = Sequential([

    Embedding(
        input_dim=5000,
        output_dim=128
    ),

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
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/models/text_pipeline/text_model.h5"
)

print("\nModel saved successfully!")


plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.legend([
    "Train",
    "Validation"
])

plt.title("Text Model Accuracy")

plt.savefig(
"/content/drive/MyDrive/Multimodal-Emotion-Recognition/Results/plots/text_accuracy.png"
)

print("Training completed!")
