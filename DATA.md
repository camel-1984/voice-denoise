# Источники и данные

Проект вырос из HW08 курса машинного обучения ИТМО (Software Engineering). Постановка и исходный учебный каркас - Кирилл Захаров, [учебный репозиторий](https://github.com/ITMO-SE-ML/hw08-voice-denoise-camel-1984). В портфолио вошли моя реализация моделей и генератора, самостоятельный запуск, результаты и демонстрация.

Cassia Valentini-Botinhao (2017). *Noisy speech database for training speech enhancement algorithms and TTS models, 2016*. University of Edinburgh, Centre for Speech Technology Research. [Набор данных](https://doi.org/10.7488/ds/2117) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Учебная подвыборка содержит моно 16 кГц, масштабирование по пику, разбиение по дикторам и добавленный шум на тесте. Демо использует одну тестовую запись `17fe6eba1284a0b915f4` из этой подвыборки. Зашумлённый вход и выходы двух моделей закодированы в MP3.

## Воспроизведение

Скачайте [учебный архив](https://disk.yandex.ru/d/CJThAf7zgYS4qw) и извлеките папку `data`. В `train.jsonl` и `val.jsonl` нужны поля `id`, `speaker_id`, `duration_s` и `clean`. Для оценки holdout скачайте [отдельные эталоны](https://disk.yandex.ru/d/jMk4mQTC_e-vRA) и положите записи в `data/test/clean/`. Создайте парный манифест по именам исходного теста:

```bash
python - <<'PY'
import json
from pathlib import Path

data = Path("data")
rows = [json.loads(line) for line in (data / "test.jsonl").read_text().splitlines()]
for row in rows:
    row["clean"] = f"test/clean/{row['id']}.wav"
    if not (data / row["clean"]).is_file():
        raise FileNotFoundError(data / row["clean"])
(data / "test_paired.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
PY
python benchmark.py --data data --test data/test_paired.jsonl
```

Без `--test` скрипт выполняет обучение и валидацию. Seed генерации смесей - 2026, seed выборки train и validation - 2026 и 2027, seed обучения - 42. В выборку входят 8 записей каждого диктора train, 24 записи каждого диктора validation и 5 уровней SNR на каждую валидационную запись. Для всех запусков одинаковы Adam, шаг 0,001, batch size 256 и 5 эпох. Внутри прогона веса выбираются по минимуму validation loss, между вариантами каждой архитектуры - по максимуму SI-SDR на фиксированных смесях. Агрегаты записываются в `artifacts/benchmark.json`.
