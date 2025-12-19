# Бонусное ДЗ: Triton + FAISS поиск ближайших соседей

## Что сделано

Реализована система поиска ближайших соседей для 100к эмбеддингов с использованием FAISS и Triton Inference Server. В качестве модели эмбеддингов использовал `sentence-transformers/all-MiniLM-L6-v2` из HuggingFace.

## Структура проекта

```
bonus_hw/
├── prepare_embeddings.py      # Генерация 100к эмбеддингов и FAISS индекса
├── test_triton_faiss.py       # Тест интеграции Triton + FAISS
├── Dockerfile                 # Образ Triton с установленным FAISS
├── requirements.txt           # Зависимости
├── README.md                  # Этот файл
│
├── artifacts/                 # Сгенерированные данные
│   ├── embeddings.npy         # Эмбеддинги (100k x 384)
│   ├── texts.pkl              # Тексты
│   ├── faiss_index.bin        # FAISS индекс
│   └── metadata.json          # Метаданные
│
└── model_repository/         # Triton model repository
    └── faiss_search/
        ├── config.pbtxt       # Конфигурация модели
        └── 1/
            ├── model.py       # Python backend
            └── faiss_index.bin
```

## Как запустить

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Генерация эмбеддингов

```bash
python prepare_embeddings.py
```

Скрипт создаст 100к синтетических текстов, вычислит для них эмбеддинги и построит FAISS индекс. Время выполнения около 2-3 минут на CPU.

### 3. Сборка Docker образа

Стандартный образ Triton не содержит FAISS, поэтому нужен кастомный образ:

```bash
docker build -t triton-faiss:latest .
```

### 4. Запуск Triton

Сначала скопируйте индекс в директорию модели:

```bash
cp artifacts/faiss_index.bin model_repository/faiss_search/1/
```

Затем запустите Triton:

```bash
docker run --rm -d --name triton-faiss-server \
    -p 8000:8000 -p 8001:8001 -p 8002:8002 \
    -v $(pwd)/model_repository:/models \
    -v $(pwd)/artifacts:/artifacts:ro \
    triton-faiss:latest tritonserver --model-repository=/models
```

### 5. Запуск теста

```bash
python test_triton_faiss.py
```

Тест проверяет, что для нескольких объектов из датасета первый найденный сосед совпадает с самим объектом (self-retrieval).

## Результаты

### Генерация эмбеддингов

- Модель: `sentence-transformers/all-MiniLM-L6-v2` (384 dim)
- Количество эмбеддингов: 100,000
- Размер эмбеддингов: (100000, 384)
- FAISS индекс: IVFFlat с 100 кластерами
- Время генерации: ~2.5 минуты на CPU

### Тестирование

Тест проверяет 7 индексов из датасета: [0, 42, 100, 1000, 9999, 50000, 99999]

Результат: **7/7 тестов пройдено (100%)**

Для каждого тестового объекта:
1. Вычисляется эмбеддинг с помощью модели
2. Отправляется запрос в Triton
3. Проверяется, что первый найденный сосед = сам объект

Пример вывода:
```
[PASS] Index      0: first neighbor = 0
[PASS] Index     42: first neighbor = 42
[PASS] Index    100: first neighbor = 100
...
[SUCCESS] ALL TESTS PASSED!
```

### Размеры файлов

- embeddings.npy: 146.5 MB
- faiss_index.bin: 147.4 MB
- texts.pkl: 3.5 MB
- Итого: ~297 MB

## Технические детали

### FAISS индекс

- Тип: IVFFlat с Inner Product метрикой
- Кластеры: 100
- nprobe: 10
- Нормализация: L2 для косинусного сходства

### Triton модель

Python backend модель, которая:
- Загружает FAISS индекс при инициализации
- Принимает эмбеддинг размерности 384
- Возвращает top-k ближайших соседей с расстояниями

Конфигурация в `model_repository/faiss_search/config.pbtxt`:
- Backend: python
- Input: QUERY_EMBEDDING (FP32, dims=[384]), TOP_K (INT32, optional)
- Output: NEIGHBOR_IDS (INT64), DISTANCES (FP32)

### Docker образ

Стандартный образ Triton не содержит faiss, поэтому создан кастомный Dockerfile:

```dockerfile
FROM nvcr.io/nvidia/tritonserver:24.01-py3
RUN pip install --no-cache-dir faiss-cpu numpy
```

## Выводы

1. Интеграция Triton + FAISS работает корректно. Python backend позволяет легко интегрировать произвольную логику.

2. Для всех тестовых объектов первый найденный сосед совпадает с самим объектом, что подтверждает корректность работы системы.

3. FAISS IVFFlat индекс обеспечивает быстрый поиск даже для больших датасетов (100к векторов).

4. Кастомный Docker образ необходим, так как стандартный Triton не содержит FAISS.
