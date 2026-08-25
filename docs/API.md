# Stylograph Inference API

HTTP-интерфейс сервиса инференса модели **Стилограф**.

**Базовый URL:** `http://<host>:8090`  
**Координаты bbox:** пиксели исходного изображения страницы, ось X вправо, ось Y вниз.

## Обзор

| Метод | Путь | Назначение |
|-------|------|------------|
| GET | `/health` | Статус сервиса и глубина очереди |
| GET | `/ready` | Готовность к приёму запросов |
| GET | `/metrics` | Метрики Prometheus |
| POST | `/v1/predict` | Полная страница + маски (для UI) |
| POST | `/v1/infer` | Стили по bbox; маски опционально |
| POST | `/v1/infer/json` | То же, изображение в base64 |

Запросы принимаются параллельно, инференс — последовательно (FIFO). При переполнении очереди — HTTP `503`.

## Каналы стиля

| Поле | Канал | Диапазон | Смысл |
|------|-------|----------|-------|
| `B` | Bold | 0…1 | Полужирное |
| `I` | Italic | 0…1 | Курсив |
| `U` | Underline | 0…1 | Подчёркивание |
| `Size` | Size | 0…1 | Нормализованный кегль |

**Код стиля** (`style_code`): кегль + флаги `B`/`I`/`U` (порог ≥ 0.4). Примеры: `T12`, `T12-B`, `T14-IU`.

## POST `/v1/infer`

```bash
curl -X POST "http://localhost:8090/v1/infer" \
  -F "image=@page.png" \
  -F 'bboxes=[{"x0":72,"y0":120,"x1":480,"y1":145}]'
```

Ответ содержит `results[].style_code`, `results[].channels`, тайминги очереди.

## POST `/v1/predict`

То же, но `include_masks=true` по умолчанию — возвращает `mask_biu_base64` / `mask_fsize_base64`.

## POST `/v1/infer/json`

```json
{
  "image_base64": "<base64 PNG или JPEG>",
  "bboxes": [{"x0": 72, "y0": 120, "x1": 480, "y1": 145}],
  "include_masks": false
}
```

## Служебные эндпоинты

- `GET /health` → `{status, model, device, queue_depth}`
- `GET /ready` → `{ready, model_loaded, queue_running}`
- `GET /metrics` → Prometheus text

## Ошибки

| HTTP | Причина |
|------|---------|
| 400 | Невалидное изображение / JSON bbox |
| 503 | Очередь переполнена |
| 500 | Ошибка инференса |

## Переменные окружения

| Переменная | Описание |
|------------|----------|
| `STYLOGRAPH_CONFIG` | Путь к YAML (по умолчанию `configs/stylograph_service.yaml`) |
| `STYLOGRAPH_HF_REPO` | HF repo для автозагрузки весов |
| `STYLOGRAPH_HF_FILENAME` | Имя файла в HF repo |

## Интеграция

1. VLM / детектор → bbox фрагментов текста  
2. Рендер PDF → `page.png` (DPI **150**, RGB)  
3. `POST /v1/infer` с image + bboxes  
4. Сравнить `style_code` / каналы с эталоном оформления  
