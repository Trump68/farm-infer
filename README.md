# Stylograph

Минимальный проект **только для инференса** модели Стилограф (U-Net), выделенный из [TypoExtract](https://git.nic.etu/farmadoc/ai-prototypes/stylograph_train) (`stylograph_train`).

По изображению страницы документа строит карту стиля (каналы F / B / I / U / Size) и агрегирует стили по bbox → коды вида `T12-B`, `T14-IU`.

Обучение, синтетика, viewer и contextograph **не входят** в этот репозиторий.

## Быстрый старт

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -e ".[dev]"

# Веса (Hugging Face ros42/stylograph) или скопируйте из stylograph_train/checkpoints/best.pt
stylograph-fetch-weights

# CLI
stylograph-predict --image page.png --bboxes "[{\"x0\":72,\"y0\":120,\"x1\":480,\"y1\":145}]" --device cpu

# HTTP API :8090
stylograph-serve --config configs/stylograph_service.yaml
```

Для CPU в `configs/stylograph_service.yaml` поставьте `model.device: cpu`.

## API

| Метод | Путь | Назначение |
|-------|------|------------|
| GET | `/health` | Статус |
| GET | `/ready` | Readiness |
| GET | `/metrics` | Prometheus |
| POST | `/v1/infer` | Стили по bbox |
| POST | `/v1/predict` | Страница + маски |
| POST | `/v1/infer/json` | То же, image base64 |

Подробности: [docs/API.md](docs/API.md).

```bash
curl -X POST "http://localhost:8090/v1/infer" \
  -F "image=@page.png" \
  -F 'bboxes=[{"x0":72,"y0":120,"x1":480,"y1":145}]'
```

## Docker (GPU)

```bash
cd docker
docker compose up stylograph
```

## Структура

```
src/stylograph/
  models/unet.py       # U-Net
  inference/predict.py # загрузка чекпоинта + predict
  aggregation/bbox.py  # агрегация стиля по bbox
  service/             # FastAPI + очередь FIFO
  cli/                 # predict / serve / fetch-weights
configs/
  stylograph_service.yaml
checkpoints/           # best.pt (не в git)
```

## Важные допущения

- Рендер страницы: **DPI 150**, RGB
- Выход маски: stride **4** (H/4 × W/4)
- Кегли: 10–14 pt через `size_mapping`
- Веса: [huggingface.co/ros42/stylograph](https://huggingface.co/ros42/stylograph)

## Связь с TypoExtract

Этот репозиторий — срез инференса Стилографа. Обучение и остальные модели остаются в TypoExtract:

**https://git.nic.etu/farmadoc/ai-prototypes/stylograph_train**
