import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from utils.feature_extraction import extract_features

emotions = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

X, y = [], []

for root, dirs, files in os.walk('dataset/ravdess'):
    for file in files:
        if file.endswith('.wav'):
            emotion = emotions[file.split('-')[2]]
            path = os.path.join(root, file)
            feature = extract_features(path)

            X.append(feature)
            y.append(emotion)

X = np.array(X)

encoder = LabelEncoder()
y = to_categorical(encoder.fit_transform(y))

X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    Conv1D(64, 3, activation='relu', input_shape=(40,1)),
    Dropout(0.3),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(y.shape[1], activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=30, batch_size=32)

loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)

model.save('model.h5')
np.save('classes.npy', encoder.classes_)