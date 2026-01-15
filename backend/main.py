"""
VoiceID - Backend API для биометрической идентификации по голосу
Основан на FastAPI с поддержкой Random Forest и SVM моделей
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import librosa
import numpy as np
import joblib
import soundfile as sf
from io import BytesIO
import json
from datetime import datetime
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VoiceID API", version="1.0.0")

# CORS для работы с frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============== Модели данных ==============
class IdentificationResult(BaseModel):
    speaker_id: str
    speaker_name: str
    confidence: float
    model_used: str
    processing_time: float
    all_predictions: Dict[str, float]

class ProfileInfo(BaseModel):
    speaker_id: str
    speaker_name: str
    samples_count: int
    created_at: str

class AudioFeatures(BaseModel):
    mfcc_mean: List[float]
    mfcc_std: List[float]
    chroma_mean: List[float]
    spectral_centroid: float
    zcr: float

# ============== Глобальные переменные ==============
models = {}
speaker_profiles = {}
feature_scaler = None

# ============== Функции извлечения признаков ==============
def extract_features(audio_data: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Извлекает акустические признаки из аудиосигнала
    
    Признаки:
    - 13 MFCC (mean + std) = 26 признаков
    - 12 Chroma (mean + std) = 24 признака
    - Spectral Centroid (mean + std) = 2 признака
    - Zero Crossing Rate (mean + std) = 2 признака
    Итого: 54 признака
    """
    try:
        # MFCC - мел-частотные кепстральные коэффициенты
        mfcc = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # Chroma - тональные признаки
        chroma = librosa.feature.chroma_stft(y=audio_data, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)
        
        # Spectral Centroid - спектральный центр тяжести
        spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=sr)
        sc_mean = np.mean(spectral_centroid)
        sc_std = np.std(spectral_centroid)
        
        # Zero Crossing Rate - частота пересечения нуля
        zcr = librosa.feature.zero_crossing_rate(audio_data)
        zcr_mean = np.mean(zcr)
        zcr_std = np.std(zcr)
        
        # Объединяем все признаки
        features = np.concatenate([
            mfcc_mean, mfcc_std,
            chroma_mean, chroma_std,
            [sc_mean, sc_std],
            [zcr_mean, zcr_std]
        ])
        
        return features.reshape(1, -1)
        
    except Exception as e:
        logger.error(f"Ошибка извлечения признаков: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка обработки аудио: {str(e)}")

def validate_audio(audio_data: np.ndarray, sr: int, min_duration: float = 1.0) -> bool:
    """Валидация аудиозаписи"""
    duration = len(audio_data) / sr
    
    if duration < min_duration:
        raise HTTPException(
            status_code=400, 
            detail=f"Слишком короткая запись: {duration:.2f}с (минимум {min_duration}с)"
        )
    
    # Проверка на тишину
    rms = np.sqrt(np.mean(audio_data**2))
    if rms < 0.01:
        raise HTTPException(
            status_code=400,
            detail="Запись содержит только тишину"
        )
    
    return True

# ============== API Endpoints ==============

@app.on_event("startup")
async def load_models():
    """Загрузка обученных моделей при старте сервера"""
    global models, speaker_profiles, feature_scaler
    
    try:
        # Загрузка моделей (предполагается, что они сохранены)
        models['random_forest'] = joblib.load('models/random_forest_model.pkl')
        models['svm'] = joblib.load('models/svm_model.pkl')
        feature_scaler = joblib.load('models/feature_scaler.pkl')
        
        # Загрузка профилей спикеров
        with open('data/speaker_profiles.json', 'r', encoding='utf-8') as f:
            speaker_profiles = json.load(f)
        
        logger.info(f"Загружено моделей: {len(models)}")
        logger.info(f"Загружено профилей: {len(speaker_profiles)}")
        
    except FileNotFoundError as e:
        logger.warning(f"Файлы моделей не найдены: {e}")
        logger.warning("Сервер запущен без предобученных моделей")
        # Создаем заглушки для демонстрации
        speaker_profiles = {
            f"speaker_{i:03d}": {
                "name": f"Speaker {i}",
                "samples_count": 50,
                "created_at": "2024-01-01"
            } for i in range(1, 50)
        }

@app.get("/")
async def root():
    """Информация об API"""
    return {
        "service": "VoiceID - Биометрическая идентификация по голосу",
        "version": "1.0.0",
        "models_loaded": list(models.keys()),
        "speakers_count": len(speaker_profiles),
        "status": "active"
    }

@app.get("/api/health")
async def health_check():
    """Проверка состояния сервиса"""
    return {
        "status": "healthy",
        "models_available": len(models) > 0,
        "speakers_registered": len(speaker_profiles)
    }

@app.post("/api/identify", response_model=IdentificationResult)
async def identify_speaker(
    audio: UploadFile = File(...),
    model_name: str = "random_forest"
):
    """
    Идентификация говорящего по аудиозаписи
    
    Args:
        audio: Аудиофайл (WAV, MP3, OGG)
        model_name: Название модели ('random_forest' или 'svm')
    
    Returns:
        Результат идентификации с уверенностью
    """
    start_time = datetime.now()
    
    try:
        # Проверка модели
        if model_name not in models:
            raise HTTPException(
                status_code=400,
                detail=f"Модель '{model_name}' не найдена. Доступны: {list(models.keys())}"
            )
        
        # Чтение аудиофайла
        audio_bytes = await audio.read()
        audio_data, sr = sf.read(BytesIO(audio_bytes))
        
        # Приведение к моно и нужной частоте дискретизации
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        if sr != 16000:
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
            sr = 16000
        
        # Валидация
        validate_audio(audio_data, sr)
        
        # Извлечение признаков
        features = extract_features(audio_data, sr)
        
        # Нормализация признаков
        if feature_scaler is not None:
            features = feature_scaler.transform(features)
        
        # Предсказание
        model = models[model_name]
        prediction = model.predict(features)[0]
        
        # Получение вероятностей
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features)[0]
            confidence = float(np.max(probabilities))
            
            # Топ-3 предсказания
            top_indices = np.argsort(probabilities)[-3:][::-1]
            all_predictions = {
                f"speaker_{idx:03d}": float(probabilities[idx])
                for idx in top_indices
            }
        else:
            confidence = 0.95  # Для моделей без predict_proba
            all_predictions = {prediction: confidence}
        
        # Получение информации о спикере
        speaker_id = prediction if isinstance(prediction, str) else f"speaker_{int(prediction):03d}"
        speaker_info = speaker_profiles.get(speaker_id, {
            "name": speaker_id,
            "samples_count": 0
        })
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return IdentificationResult(
            speaker_id=speaker_id,
            speaker_name=speaker_info.get("name", speaker_id),
            confidence=confidence,
            model_used=model_name,
            processing_time=processing_time,
            all_predictions=all_predictions
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка идентификации: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/profiles", response_model=List[ProfileInfo])
async def get_profiles():
    """Получение списка всех зарегистрированных профилей"""
    profiles = []
    for speaker_id, info in speaker_profiles.items():
        profiles.append(ProfileInfo(
            speaker_id=speaker_id,
            speaker_name=info.get("name", speaker_id),
            samples_count=info.get("samples_count", 0),
            created_at=info.get("created_at", "unknown")
        ))
    return profiles

@app.get("/api/models")
async def get_available_models():
    """Список доступных моделей классификации"""
    model_info = []
    for name, model in models.items():
        model_info.append({
            "name": name,
            "type": type(model).__name__,
            "ready": True
        })
    return {"models": model_info}

@app.post("/api/extract-features", response_model=AudioFeatures)
async def extract_audio_features(audio: UploadFile = File(...)):
    """
    Извлечение и визуализация признаков из аудио
    (для аналитики и отладки)
    """
    try:
        audio_bytes = await audio.read()
        audio_data, sr = sf.read(BytesIO(audio_bytes))
        
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        if sr != 16000:
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
            sr = 16000
        
        # Извлечение признаков
        mfcc = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=audio_data, sr=sr)
        sc = librosa.feature.spectral_centroid(y=audio_data, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(audio_data)
        
        return AudioFeatures(
            mfcc_mean=np.mean(mfcc, axis=1).tolist(),
            mfcc_std=np.std(mfcc, axis=1).tolist(),
            chroma_mean=np.mean(chroma, axis=1).tolist(),
            spectral_centroid=float(np.mean(sc)),
            zcr=float(np.mean(zcr))
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)