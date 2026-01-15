import os
import json
import shutil

DATA_DIR = "./data/speaker_audio"
PROFILE_FILE = "./data/speaker_profiles.json"

# Загружаем профили
with open(PROFILE_FILE, "r") as f:
    profiles = json.load(f)

for speaker_id in profiles.keys():
    # Формируем правильное имя папки
    correct_folder_name = f"Speaker_{speaker_id.split('_')[1].zfill(4)}"
    correct_folder_path = os.path.join(DATA_DIR, correct_folder_name)

    # Если уже существует — ничего не делаем
    if os.path.exists(correct_folder_path):
        continue

    # Пытаемся найти папку с "похожим" именем (игнорируя регистр и лишние нули)
    possible_folders = [f for f in os.listdir(DATA_DIR)
                        if f.lower().replace("speaker", "").lstrip("0") == speaker_id.split("_")[1].lstrip("0")]

    if possible_folders:
        old_folder_path = os.path.join(DATA_DIR, possible_folders[0])
        print(f"Переименовываем {old_folder_path} → {correct_folder_path}")
        shutil.move(old_folder_path, correct_folder_path)
    else:
        print(f"⚠️ Папка не найдена для {speaker_id}")