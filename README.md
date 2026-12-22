# ДЗ 3: LoRA и вызовы инструментов

Яковенко Илья Олегович, М05-512д. Базовая модель: `Qwen/Qwen3.5-0.8B`. Эксперименты проведены на Google Colab T4; для обучения использовался только `train.jsonl` задания. При подготовке работы использовался ИИ-ассистент.

**Адаптер:** [скачать архив из релиза](https://github.com/IlyaYakovenko/mipt-hw03-lora-tools/releases/tag/v1.0-adapter). Итоговые ответы и ответы базовой модели находятся в корне репозитория. Повторный запуск опубликованного кода и адаптера на T4 дал совпадение 25 из 25 ответов (случайная выборка, seed 42).

## Установка и данные

В среде с NVIDIA GPU установите зависимости и получите данные из репозитория курса. Папку данных не нужно добавлять в репозиторий решения:

```bash
pip install -r requirements.txt
git clone --depth 1 --branch mipt_26f https://github.com/Dustin-RS/LLM_MIPT.git course
```

На T4 используются `fp16=True`, `bf16=False`, базовые веса float32. Первое выполнение может включать компиляцию ядер `fla-core`.

Скачайте и распакуйте опубликованный адаптер:

```bash
wget -O adapter.zip https://github.com/IlyaYakovenko/mipt-hw03-lora-tools/releases/download/v1.0-adapter/adapter_for_release.zip
mkdir -p adapter
unzip -o adapter.zip -d adapter
```

## Обучение и предсказания

Обучение итоговой конфигурации с нуля:

```bash
python train.py --train course/homeworks/hw03_lora_tools/data/train.jsonl --output adapter --max-examples 5000 --rank 16 --alpha 32 --target all
```

Получение ответов жадной генерацией:

```bash
python predict.py --adapter adapter --input course/homeworks/hw03_lora_tools/data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input course/homeworks/hw03_lora_tools/data/test_inputs.jsonl --output test_answers_base.jsonl
```

Для оценки на dev используйте тот же скрипт предсказаний и `score.py` курса:

```bash
python predict.py --adapter adapter --input course/homeworks/hw03_lora_tools/data/dev.jsonl --output dev_answers.jsonl
python course/homeworks/hw03_lora_tools/score.py --pred dev_answers.jsonl --ref course/homeworks/hw03_lora_tools/data/dev.jsonl --errors dev_errors.jsonl
```

Для воспроизведения сравнительных запусков:

```bash
python run_experiments.py --data course/homeworks/hw03_lora_tools --output experiments --max-examples 512
python collect.py --data course/homeworks/hw03_lora_tools --experiments experiments --output experiments.csv
```

Результаты и разбор ошибок описаны в `report.md`. Сохранённые ответы получены строгим JSON-разбором; `calls: null` означает, что ответ не удалось разобрать.

