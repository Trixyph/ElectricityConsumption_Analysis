import os
import json

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MODEL_DIR = os.path.join(BASE_DIR, 'models')

current_path = os.path.join(MODEL_DIR, 'current.json')
candidate_path = os.path.join(MODEL_DIR, 'model_v2.json')

with open(candidate_path, 'r', encoding='utf-8') as f:
    candidate = json.load(f)

if not candidate.get('approved', False):
    raise SystemExit("Модель не прошла проверку качества.")

model_file = 'model_v2.joblib'

if not os.path.isfile(os.path.join(MODEL_DIR, model_file)):
    raise SystemExit("Файл модели не найден.")

with open(current_path, 'r', encoding='utf-8') as f:
    current = json.load(f)

if current['version'] == 'v2':
    raise SystemExit("Модель v2 уже активна.")

new_config = {
    "version": "v2",
    "model_file": model_file,
    "threshold": candidate['threshold']
}

with open(os.path.join(MODEL_DIR, 'previous.json'),
          'w', encoding='utf-8') as f:
    json.dump(current, f, indent=4)

temp_path = current_path + '.tmp'

with open(temp_path, 'w', encoding='utf-8') as f:
    json.dump(new_config, f, indent=4)

os.replace(temp_path, current_path)

print(f"Предыдущая версия: {current['version']}")
print(f"Активная версия: {new_config['version']}")
print(f"Новый порог: {new_config['threshold']:.12f}")
print("Переключение выполнено успешно.")
