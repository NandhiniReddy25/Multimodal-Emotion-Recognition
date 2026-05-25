
Multimodal Emotion Recognition

Project Overview

This project is a Multimodal Emotion Recognition System that detects human emotions using:

- Speech Features
- Text Features
- Fusion of Speech and Text

The project uses Deep Learning models to improve emotion recognition accuracy.

--------------------------------------------------

Dataset Used

TESS Toronto Emotional Speech Dataset

Dataset contains emotional speech audio samples such as:

- angry
- happy
- sad
- fear
- disgust
- neutral
- surprise

--------------------------------------------------

Models Used :

Speech Pipeline

Architecture:

MFCC → CNN → LSTM → Dense → Emotion

Features:
- MFCC Feature Extraction
- CNN for feature learning
- LSTM for temporal learning

--------------------------------------------------

Text Pipeline

Architecture:

Tokenizer → BiLSTM → Dense → Emotion

Features:
- Text tokenization
- Sequence padding
- Bidirectional LSTM

--------------------------------------------------

Fusion Pipeline

Architecture:

Speech Features + Text Features
↓
Concatenation
↓
Dense Layers
↓
Emotion Prediction

Features:
- Multimodal fusion
- Feature concatenation
- Deep neural network classification

--------------------------------------------------

Results

Speech Pipeline
Architecture : MFCC → CNN → LSTM → Dense
Accuracy     : 99.82%

Text Pipeline
Architecture : Tokenizer → BiLSTM → Dense
Accuracy     : 100%

Fusion Pipeline
Architecture : Speech + Text Fusion → Dense
Accuracy     : 100%

--------------------------------------------------

Technologies Used

- Python
- TensorFlow
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

--------------------------------------------------

How to Run the Project

1. Open Google Colab or Jupyter Notebook

2. Install required libraries:

pip install -r requirements.txt

3. Run the training files:

- speech_pipeline/train.py
- text_pipeline/train.py
- fusion_pipeline/train.py

4. Run the testing files:

- speech_pipeline/test.py
- text_pipeline/test.py
- fusion_pipeline/test.py

5. Output:

- Accuracy graphs
- Loss graphs
- Confusion matrices
- Predicted emotion results

--------------------------------------------------

Output

The system predicts emotions from:

- speech input
- text input
- multimodal fusion input

--------------------------------------------------

Conclusion

The fusion model achieved the highest overall performance for emotion recognition using multimodal learning.
