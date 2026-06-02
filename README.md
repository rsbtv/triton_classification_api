# Triton Image Classification Project

Проект демонстрирует развёртывание модели классификации изображений на NVIDIA Triton Inference Server, проксирование запросов через FastAPI Gateway, мониторинг в связке Prometheus + Grafana и нагрузочное тестирование с оценкой влияния Dynamic Batching.[file:311]

## Архитектура решения

Архитектура состоит из четырёх основных компонент:[file:311]

- **Triton Inference Server**  
  Загружает ONNX‑модель `image_classifier` из model repository, принимает HTTP‑запросы инференса и экспортирует метрики в формате Prometheus (`nv_inference_*`).[file:311]

- **FastAPI Gateway**  
  Лёгкий REST‑шлюз перед Triton. Принимает запросы `POST /predict` от клиентов (изображение как файл), выполняет предобработку (resize 224×224, приведение к `float32`), формирует HTTP v2 запрос к Triton и возвращает JSON с предсказанным классом и вероятностями.[file:311]

- **Prometheus**  
  Снимает метрики с Triton (порт `8002`) и FastAPI и хранит временные ряды для построения графиков в Grafana.[file:311]

- **Grafana**  
  Отображает дашборд `Triton Inference Monitoring` с основными метриками: RPS, латентность (p50/p95/p99), размер очереди запросов, счётчики успешных/неуспешных запросов, время в очереди.[file:311]

Структура проекта:

```text
triton-ml-project/
├── docker-compose.yml
├── model_repository/
│   └── image_classifier/
│       ├── config.pbtxt
│       └── 1/
│           └── model.onnx
├── api/
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── prometheus/
│   └── prometheus.yml
└── grafana/
    ├── dashboards/
    │   └── triton.json
    └── provisioning/
        ├── dashboards/
        │   └── dashboards.yml
        └── datasources/
            └── datasources.yml
```

## Инструкция по запуску

### 1. Подготовка модели

1. Поместите экспортированную ONNX‑модель в:

   ```text
   model_repository/image_classifier/1/model.onnx
   ```

2. В `model_repository/image_classifier/config.pbtxt` убедитесь, что:[file:311]

   - имя модели — `image_classifier`;
   - вход:

     ```protobuf
     input [
       {
         name: "input"
         data_type: TYPE_FP32
         dims: [ 224, 224, 3 ]
       }
     ]
     ```

   - выход (имя совпадает с ONNX, по логу Triton — `Identity:0`):

     ```protobuf
     output [
       {
         name: "Identity:0"
         data_type: TYPE_FP32
         dims: [ 5 ]
       }
     ]
     ```

### 2. Запуск стека

В корне проекта:

```bash
docker-compose up -d --build
```

Проверьте статус сервисов:

```bash
docker-compose ps
```

Убедитесь, что контейнеры `triton`, `api`, `prometheus`, `grafana` находятся в состоянии `Up`.[file:311]

### 3. Проверка Triton и API

Проверка, что модель загружена в Triton:

```bash
curl localhost:8000/v2/models/image_classifier
curl localhost:8000/v2/health/ready
```

Тестовый запрос к API через Swagger UI:

- открыть `http://localhost:8080/docs`;[file:311]
- в `POST /predict` выбрать файл с изображением (`file = *.jpg/.png`);
- отправить запрос и убедиться, что в ответе есть `predicted_class` и `probabilities`.

## API endpoints

Все эндпоинты реализованы во `api/main.py`.[file:311]

### `GET /health`

Проверка состояния API и доступности Triton.

**Ответ (пример):**

```json
{
  "api": "ok",
  "triton": "ok",
  "model": "image_classifier",
  "model_ready": true,
  "metrics_available": true
}
```

### `GET /classes`

Возвращает список классов модели и их количество.

**Пример:**

```json
{
  "model": "image_classifier",
  "classes": ["daisy", "dandelion", "roses", "sunflowers", "tulips"],
  "count": 5
}
```

### `POST /predict`

Классификация изображения.

- Формат: `multipart/form-data`.
- Параметры:
  - `file` — файл изображения (`.jpg` / `.png`).

**Пример запроса (curl):**

```bash
curl -X POST "http://localhost:8080/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@images.jpg;type=image/jpeg"
```

**Пример ответа:**

```json
{
  "predicted_class": "roses",
  "predicted_index": 2,
  "confidence": 0.91,
  "probabilities": {
    "daisy": 0.02,
    "dandelion": 0.01,
    "roses": 0.91,
    "sunflowers": 0.04,
    "tulips": 0.02
  }
}
```

## Результаты нагрузочного тестирования

Нагрузочный тест выполнялся скриптом на `asyncio + aiohttp`, который отправлял 1000 запросов с конкурентностью 50 к `POST /predict` (multipart/form-data с полем `file`).[file:311]

Измерялись:

- средняя латентность;
- p95, p99;
- количество успешных и неуспешных запросов;
- Throughput (RPS).

Тест повторялся для разных конфигураций Dynamic Batching (`config.pbtxt`).

### Таблица результатов

| Конфигурация   | Avg Latency (ms) | P95 (ms) | P99 (ms) | Throughput (RPS) |
|----------------|------------------|----------|----------|------------------|
| Без батчинга   | 634.96           | 816.96   | 1122.92  | 78.12            |
| Малый батч     | 696.78           | 849.12   | 1156.49  | 71.16            |
| Средний батч   | 651.25           | 802.63   | 1261.09  | 75.84            |
| Большой батч   | 613.11           | 801.67   | 988.35   | 79.86            |

(значения — по результатам скрипта `test_client.py` с 1000 запросами и 50 параллельными).

Графики сравнения строились в виде:

- линии для Avg / P95 / P99 по конфигурациям;
- линия или столбцы для Throughput по конфигурациям.

## Скриншоты Grafana‑дашборда

В Grafana был создан дашборд `Triton Inference Monitoring` с панелями:[file:311]

1. **Requests per Second (RPS)**  
   - PromQL:

     ```promql
     rate(nv_inference_request_success{model="image_classifier"}[1m])
     ```

     и

     ```promql
     rate(nv_inference_request_failure{model="image_classifier"}[1m])
     ```

2. **Inference Latency (p50, p95, p99)**  
   - PromQL:

     ```promql
     histogram_quantile(
       0.50,
       rate(nv_inference_request_duration_us_bucket{model="image_classifier"}[1m])
     )
     ```

     и аналогично для 0.95 и 0.99.[file:311]

3. **Pending Requests (Queue)**  

   ```promql
   nv_inference_pending_request_count{model="image_classifier"}
   ```

4. **Total Requests (успешные / неуспешные)**  

   ```promql
   nv_inference_request_success{model="image_classifier"}
   nv_inference_request_failure{model="image_classifier"}
   ```

5. **Queue Time (опционально)**  

   ```promql
   rate(nv_inference_queue_duration_us_sum{model="image_classifier"}[1m])
     / rate(nv_inference_queue_duration_us_count{model="image_classifier"}[1m])
   ```

В репозитории рекомендуется добавить скриншоты дашборда в папку `docs/` или `grafana/dashboards/` и дать ссылки на них в этом разделе.

## Выводы о производительности

На основе таблицы и графиков можно сделать следующие выводы:

- **Без батчинга** система показывает базовый уровень: средняя латентность ~635 ms, throughput ~78 RPS.
- **Малый батч [2,4]** ухудшает и latency, и throughput: средняя задержка растёт до ~697 ms, p95/p99 также выше, throughput падает до ~71 RPS — то есть динамический батчинг с маленьким размером пачки в данном сценарии неэффективен.
- **Средний батч [4,8,16]** даёт небольшое улучшение p95 по сравнению с режимом без батчинга, но увеличивает p99 и не даёт выигрыша по throughput (75.84 RPS).[file:311]
- **Большой батч [8,16,32]** показывает лучшие результаты: минимальная средняя латентность (~613 ms), хороший p95/p99 и максимальный throughput (~79.86 RPS). Для этой модели и профиля нагрузки крупные батчи дают наилучший баланс между скоростью и устойчивостью хвостовых задержек.

В целом, Dynamic Batching позволяет улучшить производительность Triton‑сервера, но эффект зависит от конкретной модели и конфигурации: слишком маленькие батчи только добавляют задержку в очереди, тогда как правильно подобранный крупный батч увеличивает пропускную способность и снижает p99‑латентность.