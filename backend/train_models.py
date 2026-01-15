import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import librosa

# Пути
DATA_DIR = "./data/speaker_audio"
PROFILE_FILE = "./data/speaker_profiles.json"
MODEL_DIR = "./models"

os.makedirs(MODEL_DIR, exist_ok=True)

# Загружаем профили спикеров
with open(PROFILE_FILE, "r") as f:
    profiles = json.load(f)

speaker_ids = list(profiles.keys())

X = []
y = []

# Извлекаем признаки из каждого аудио
for speaker_id in speaker_ids:
    # Преобразуем ID из JSON в папку
    # speaker_001 -> Speaker_0000, Speaker_002 -> Speaker_0001 и т.д.
    speaker_num = int(speaker_id.split('_')[1]) - 1  # если папки нумеруются с 0
    speaker_folder = f"Speaker_{str(speaker_num).zfill(4)}"
    speaker_path = os.path.join(DATA_DIR, speaker_folder)

    if not os.path.exists(speaker_path):
        print(f"Папка не найдена для {speaker_id}: {speaker_path}")
        continue

    for file in os.listdir(speaker_path):
        if file.endswith(".wav"):
            file_path = os.path.join(speaker_path, file)
            y_audio, sr = librosa.load(file_path, sr=None)
            mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis=1)
            X.append(mfcc_mean)
            y.append(speaker_id)

X = np.array(X)
y = np.array(y)

if len(X) == 0:
    raise ValueError("Не найдено ни одного аудиофайла. Проверьте пути и соответствие папок спикеров.")

# Кодируем метки
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Разбиваем на тренировочную и тестовую выборку
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# RandomForest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
joblib.dump((rf, le), os.path.join(MODEL_DIR, "random_forest.joblib"))

# SVM
svm = SVC(probability=True)
svm.fit(X_train, y_train)
joblib.dump((svm, le), os.path.join(MODEL_DIR, "svm.joblib"))

print("Модели обучены и сохранены в ./models")