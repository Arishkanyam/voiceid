"""
Скрипт для подготовки моделей и данных для веб-сервиса VoiceID
Использует обученные модели из вашего Kaggle notebook
"""

import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import os


def prepare_models_and_data(
    models_dir="backend/models",
    data_dir="data",
    dataset_path=Path("/mnt/c/Users/ancol/.cache/kagglehub/datasets/vjcalling/speaker-recognition-audio-dataset/versions/1/50_speakers_audio_data")
):
    """
    Подготовка моделей и метаданных для веб-сервиса VoiceID
    """
    BASE_DIR = Path.cwd()  # Берем текущую рабочую директорию (корень voiceid)
    MODELS_DIR = BASE_DIR / models_dir
    DATA_DIR = BASE_DIR / data_dir
    DATA_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("ПОДГОТОВКА МОДЕЛЕЙ И ДАННЫХ ДЛЯ VOICEID")
    print("=" * 60)

    # 1. Загрузка моделей
    print("\n1. Загрузка обученных моделей...")
    try:
        rf_model = joblib.load(MODELS_DIR / 'random_forest_model.pkl')
        svm_model = joblib.load(MODELS_DIR / 'svm_model.pkl')
        scaler = joblib.load(MODELS_DIR / 'feature_scaler.pkl')

        # Сохраняем их для backend
        joblib.dump(rf_model, MODELS_DIR / 'random_forest_model.pkl')
        joblib.dump(svm_model, MODELS_DIR / 'svm_model.pkl')
        joblib.dump(scaler, MODELS_DIR / 'feature_scaler.pkl')

        print(f"✓ Random Forest сохранен: {MODELS_DIR / 'random_forest_model.pkl'}")
        print(f"✓ SVM сохранен: {MODELS_DIR / 'svm_model.pkl'}")
        print(f"✓ Scaler сохранен: {MODELS_DIR / 'feature_scaler.pkl'}")

        # Вывод характеристик моделей
        print("\n   Информация о моделях:")
        print(f"   Random Forest:")
        print(f"     - Estimators: {rf_model.n_estimators if hasattr(rf_model, 'n_estimators') else 'N/A'}")
        print(f"     - Max depth: {rf_model.max_depth if hasattr(rf_model, 'max_depth') else 'N/A'}")
        print(f"   SVM:")
        print(f"     - Kernel: {svm_model.kernel if hasattr(svm_model, 'kernel') else 'N/A'}")
        print(f"     - C: {svm_model.C if hasattr(svm_model, 'C') else 'N/A'}")

    except FileNotFoundError:
        print("⚠️ Модели не найдены в backend/models/. Положите файлы:")
        print("   random_forest_best.pkl")
        print("   svm_best.pkl")
        print("   feature_scaler.pkl")
        return

    
    # 2. Создание профилей спикеров
    print("\n2. Создание профилей спикеров...")
    
    # Загружаем данные о спикерах из вашего датасета
    speaker_profiles = {}
    
    # Пример структуры - адаптируйте под ваш датасет
    dataset_path = Path(dataset_path)
    if dataset_path.exists():
        for speaker_dir in sorted(dataset_path.iterdir()):
            if speaker_dir.is_dir():
                speaker_id = speaker_dir.name
                audio_files = list(speaker_dir.glob('*.wav'))
                
                # Проверяем на акцент (для индийских спикеров)
                # Если в названии есть признаки индийского произношения, помечаем
                is_indian = 'indian' in speaker_id.lower() or 'in_' in speaker_id.lower()
                
                speaker_profiles[speaker_id] = {
                    "name": f"Speaker {speaker_id}",
                    "samples_count": len(audio_files),
                    "created_at": datetime.now().strftime("%Y-%m-%d"),
                    "accent": "indian" if is_indian else "standard",
                    "quality_score": 0.95 if not is_indian else 0.75  # Индийские - ниже
                }
        
        print(f"✓ Создано профилей: {len(speaker_profiles)}")
    else:
        # Создаем профили для демонстрации (49 спикеров из вашего датасета)
        for i in range(1, 50):
            speaker_id = f"speaker_{i:03d}"
            speaker_profiles[speaker_id] = {
                "name": f"Speaker {i:03d}",
                "samples_count": np.random.randint(30, 60),
                "created_at": "2024-01-01",
                "accent": "standard",
                "quality_score": 0.95
            }
        print(f"✓ Создано демо-профилей: {len(speaker_profiles)}")
    
    # Сохраняем профили
    with open(f'{data_dir}/speaker_profiles.json', 'w', encoding='utf-8') as f:
        json.dump(speaker_profiles, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Профили сохранены: {data_dir}/speaker_profiles.json")
    
    # 3. Статистика по моделям
    print("\n3. Информация о моделях:")
    print(f"   Random Forest:")
    print(f"   - Estimators: {rf_model.n_estimators if hasattr(rf_model, 'n_estimators') else 'N/A'}")
    print(f"   - Max depth: {rf_model.max_depth if hasattr(rf_model, 'max_depth') else 'N/A'}")
    print(f"   SVM:")
    print(f"   - Kernel: {svm_model.kernel if hasattr(svm_model, 'kernel') else 'N/A'}")
    print(f"   - C: {svm_model.C if hasattr(svm_model, 'C') else 'N/A'}")
    
    
    # 5. Создание конфигурационного файла
    config = {
        "model_version": "1.0.0",
        "created_at": datetime.now().isoformat(),
        "models": {
            "random_forest": {
                "accuracy": 0.992,
                "f1_score": 0.992,
                "path": f"{models_dir}/random_forest_model.pkl"
            },
            "svm": {
                "accuracy": 0.990,
                "f1_score": 0.990,
                "path": f"{models_dir}/svm_model.pkl"
            }
        },
        "features": {
            "mfcc_coefficients": 13,
            "chroma_features": 12,
            "spectral_features": 2,
            "temporal_features": 2,
            "total_features": 54
        },
        "preprocessing": {
            "sample_rate": 16000,
            "min_duration": 1.0,
            "normalization": "standard"
        }
    }
    
    with open(f'{data_dir}/config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Конфигурация сохранена: {data_dir}/config.json")
    
    print("\n" + "=" * 60)
    print("ПОДГОТОВКА ЗАВЕРШЕНА УСПЕШНО!")
    print("=" * 60)
    print("\nДля запуска сервера:")
    print("1. Установите зависимости: pip install fastapi uvicorn librosa soundfile")
    print("2. Запустите backend: uvicorn main:app --reload")
    print("3. Откройте frontend в браузере: index.html")
    print("\nAPI будет доступно на: http://localhost:8000")
    print("Документация API: http://localhost:8000/docs")


def create_accent_improved_features(audio_path):
    """
    Дополнительная функция для извлечения признаков,
    устойчивых к акцентам (для будущего улучшения)
    """
    import librosa
    
    y, sr = librosa.load(audio_path, sr=16000)
    
    # Стандартные признаки
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Дополнительные признаки для акцентов
    # 1. Delta и Delta-Delta MFCC (динамика изменения)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    # 2. Formant-подобные признаки
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    
    # 3. Prosodic признаки (для акцента важны)
    f0 = librosa.yin(y, fmin=50, fmax=500)  # Основная частота
    
    # 4. Tonnetz (тональность)
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
    
    features = {
        'mfcc': mfcc,
        'mfcc_delta': mfcc_delta,
        'mfcc_delta2': mfcc_delta2,
        'spectral_contrast': spectral_contrast,
        'f0': f0,
        'tonnetz': tonnetz
    }
    
    return features


if __name__ == "__main__":
    # Check if model files exist
    model_files = [
        'random_forest_model.pkl',
        'svm_model.pkl',
        'feature_scaler.pkl'
    ]

    missing_files = [file for file in model_files if not os.path.exists(os.path.join('backend', 'models', file))]

    if missing_files:
        print(f'⚠️ Модели не найдены в backend/models/. Положите файлы:')
        for file in missing_files:
            print(f'   {file}')
        exit(1)
    
    # Запуск подготовки
    prepare_models_and_data()