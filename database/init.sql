-- VoiceID Database Schema
-- PostgreSQL 15+

-- Расширения
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Таблица пользователей
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    username VARCHAR(100) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    is_active BOOLEAN DEFAULT TRUE,
    is_admin BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP
);

-- Индексы для users
CREATE INDEX idx_users_email ON users(email);
CREATE INDEX idx_users_username ON users(username);

-- Таблица голосовых профилей
CREATE TABLE IF NOT EXISTS speaker_profiles (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    speaker_id VARCHAR(50) UNIQUE NOT NULL,
    speaker_name VARCHAR(255) NOT NULL,
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    
    -- Метаданные
    samples_count INTEGER DEFAULT 0,
    accent VARCHAR(50) DEFAULT 'standard',
    quality_score FLOAT DEFAULT 0.0,
    
    -- Статистика
    total_identifications INTEGER DEFAULT 0,
    successful_identifications INTEGER DEFAULT 0,
    average_confidence FLOAT DEFAULT 0.0,
    
    -- Временные метки
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_identified_at TIMESTAMP,
    
    -- JSON поля для гибкости
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Индексы для speaker_profiles
CREATE INDEX idx_speaker_profiles_speaker_id ON speaker_profiles(speaker_id);
CREATE INDEX idx_speaker_profiles_user_id ON speaker_profiles(user_id);
CREATE INDEX idx_speaker_profiles_accent ON speaker_profiles(accent);

-- Таблица аудиозаписей
CREATE TABLE IF NOT EXISTS audio_samples (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    speaker_profile_id UUID REFERENCES speaker_profiles(id) ON DELETE CASCADE,
    
    -- Информация о файле
    file_name VARCHAR(255) NOT NULL,
    file_path VARCHAR(512),
    file_size INTEGER,
    mime_type VARCHAR(100),
    
    -- Характеристики аудио
    duration FLOAT,
    sample_rate INTEGER DEFAULT 16000,
    channels INTEGER DEFAULT 1,
    bit_depth INTEGER DEFAULT 16,
    
    -- Качество
    rms_level FLOAT,
    zcr_mean FLOAT,
    spectral_centroid FLOAT,
    silence_ratio FLOAT,
    
    -- Извлеченные признаки (JSON для гибкости)
    features JSONB,
    
    -- Временные метки
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Метаданные
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Индексы для audio_samples
CREATE INDEX idx_audio_samples_speaker_profile ON audio_samples(speaker_profile_id);
CREATE INDEX idx_audio_samples_created_at ON audio_samples(created_at);

-- Таблица моделей ML
CREATE TABLE IF NOT EXISTS ml_models (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name VARCHAR(100) UNIQUE NOT NULL,
    model_type VARCHAR(50) NOT NULL, -- 'random_forest', 'svm', 'cnn', etc.
    
    -- Версионирование
    version VARCHAR(50) NOT NULL,
    is_active BOOLEAN DEFAULT FALSE,
    
    -- Пути к файлам
    model_path VARCHAR(512),
    scaler_path VARCHAR(512),
    
    -- Метрики
    accuracy FLOAT,
    f1_score FLOAT,
    precision_score FLOAT,
    recall_score FLOAT,
    
    -- Параметры
    hyperparameters JSONB,
    
    -- Информация об обучении
    training_samples INTEGER,
    training_duration FLOAT, -- seconds
    trained_at TIMESTAMP,
    
    -- Временные метки
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Метаданные
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Индексы для ml_models
CREATE INDEX idx_ml_models_name ON ml_models(model_name);
CREATE INDEX idx_ml_models_active ON ml_models(is_active);

-- Таблица логов идентификации
CREATE TABLE IF NOT EXISTS identification_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    
    -- Связи
    user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    audio_sample_id UUID REFERENCES audio_samples(id) ON DELETE SET NULL,
    model_id UUID REFERENCES ml_models(id) ON DELETE SET NULL,
    
    -- Результаты
    predicted_speaker_id VARCHAR(50),
    actual_speaker_id VARCHAR(50),
    confidence FLOAT,
    is_correct BOOLEAN,
    
    -- Все предсказания (топ-N)
    all_predictions JSONB,
    
    -- Производительность
    processing_time FLOAT, -- seconds
    
    -- Контекст запроса
    request_ip VARCHAR(45),
    user_agent TEXT,
    
    -- Временная метка
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Метаданные
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Индексы для identification_logs
CREATE INDEX idx_identification_logs_user_id ON identification_logs(user_id);
CREATE INDEX idx_identification_logs_predicted_speaker ON identification_logs(predicted_speaker_id);
CREATE INDEX idx_identification_logs_created_at ON identification_logs(created_at);
CREATE INDEX idx_identification_logs_is_correct ON identification_logs(is_correct);

-- Таблица для хранения embeddings (для будущих улучшений)
CREATE TABLE IF NOT EXISTS voice_embeddings (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    speaker_profile_id UUID REFERENCES speaker_profiles(id) ON DELETE CASCADE,
    audio_sample_id UUID REFERENCES audio_samples(id) ON DELETE CASCADE,
    
    -- Embedding вектор
    embedding_vector FLOAT8[] NOT NULL,
    embedding_dim INTEGER NOT NULL,
    
    -- Модель, создавшая embedding
    model_name VARCHAR(100),
    
    -- Временная метка
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Индексы для voice_embeddings
CREATE INDEX idx_voice_embeddings_speaker_profile ON voice_embeddings(speaker_profile_id);
CREATE INDEX idx_voice_embeddings_audio_sample ON voice_embeddings(audio_sample_id);

-- Функция для обновления updated_at
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Триггеры для автоматического обновления updated_at
CREATE TRIGGER update_users_updated_at BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_speaker_profiles_updated_at BEFORE UPDATE ON speaker_profiles
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_ml_models_updated_at BEFORE UPDATE ON ml_models
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Представления (Views) для аналитики

-- Статистика по спикерам
CREATE OR REPLACE VIEW speaker_statistics AS
SELECT 
    sp.speaker_id,
    sp.speaker_name,
    sp.accent,
    sp.samples_count,
    sp.total_identifications,
    sp.successful_identifications,
    CASE 
        WHEN sp.total_identifications > 0 
        THEN (sp.successful_identifications::FLOAT / sp.total_identifications) * 100 
        ELSE 0 
    END AS success_rate,
    sp.average_confidence,
    COUNT(DISTINCT il.id) AS recent_identifications,
    AVG(il.confidence) AS recent_confidence
FROM speaker_profiles sp
LEFT JOIN identification_logs il ON il.predicted_speaker_id = sp.speaker_id
    AND il.created_at > CURRENT_TIMESTAMP - INTERVAL '30 days'
GROUP BY sp.speaker_id, sp.speaker_name, sp.accent, sp.samples_count, 
         sp.total_identifications, sp.successful_identifications, sp.average_confidence;

-- Производительность моделей
CREATE OR REPLACE VIEW model_performance AS
SELECT 
    m.model_name,
    m.model_type,
    m.version,
    m.accuracy,
    m.f1_score,
    COUNT(il.id) AS total_predictions,
    AVG(il.confidence) AS avg_confidence,
    AVG(il.processing_time) AS avg_processing_time,
    SUM(CASE WHEN il.is_correct THEN 1 ELSE 0 END)::FLOAT / COUNT(il.id) AS real_accuracy
FROM ml_models m
LEFT JOIN identification_logs il ON il.model_id = m.id
GROUP BY m.model_name, m.model_type, m.version, m.accuracy, m.f1_score;

-- Комментарии к таблицам
COMMENT ON TABLE users IS 'Пользователи системы';
COMMENT ON TABLE speaker_profiles IS 'Профили говорящих с метаданными';
COMMENT ON TABLE audio_samples IS 'Аудиозаписи и извлеченные признаки';
COMMENT ON TABLE ml_models IS 'Метаданные обученных моделей ML';
COMMENT ON TABLE identification_logs IS 'Логи всех идентификаций для аналитики';
COMMENT ON TABLE voice_embeddings IS 'Векторные представления голосов';

-- Вставка начальных данных

-- Создание администратора (пароль: admin123 - ИЗМЕНИТЕ В ПРОДАКШЕНЕ!)
INSERT INTO users (username, email, password_hash, is_admin) 
VALUES (
    'admin',
    'admin@voiceid.local',
    crypt('admin123', gen_salt('bf')),
    TRUE
) ON CONFLICT (username) DO NOTHING;

-- Вставка информации о моделях
INSERT INTO ml_models (model_name, model_type, version, is_active, accuracy, f1_score)
VALUES 
    ('random_forest', 'random_forest', '1.0.0', TRUE, 0.992, 0.992),
    ('svm', 'svm', '1.0.0', TRUE, 0.990, 0.990)
ON CONFLICT (model_name) DO NOTHING;

-- Гранты (если нужны дополнительные пользователи)
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO voiceid_app;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO voiceid_app;