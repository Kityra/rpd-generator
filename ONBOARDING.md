# Онбординг разработчика rpd-generator

## 1. Архитектура

Проект строит **модель деятельности профессии** — функции, рабочие задачи, знания, умения и инструменты с подтверждающими материалами и оценками экспертов. Модуль `activity/` рассчитывает модель и рекомендации по образовательной программе, а `orchestration/` использует снимок задач или источники курса для подготовки черновиков рабочих программ дисциплин (РПД). Кабинеты работают в Streamlit, состояние хранится в SQL, генерацию курсов выполняет отдельный воркер LangGraph, а планировщик ставит утверждённые курсы в очередь повторной проверки.

| Где смотреть | За что отвечает |
| --- | --- |
| [`app.py`](app.py), [`apps/router.py`](apps/router.py), [`apps/head_app.py`](apps/head_app.py) | Вход в приложение, маршруты `/teacher` и `/expert`, управление профессиями, опросами и программами. |
| [`activity/store.py`](activity/store.py), [`activity/engine.py`](activity/engine.py), [`activity/program.py`](activity/program.py) | Запись источников и голосов, расчёт версий модели, покрытие задач дисциплинами и рекомендации. |
| [`orchestration/graph.py`](orchestration/graph.py), [`workers/course_worker.py`](workers/course_worker.py), [`workers/relevance_scheduler.py`](workers/relevance_scheduler.py) | Граф подготовки курса, обработка очереди и постановка на повторный аудит. |
| [`auth/`](auth/), [`apps/common.py`](apps/common.py) | Сессии, роли и адаптеры пользователей. Кабинеты читают справочники Yandex или внешний SQL, а в режиме разработки могут читать локальный TXT. |
| [`storage/`](storage/), [`domain/schemas.py`](domain/schemas.py), [`domain/export.py`](domain/export.py) | SQL-модели, транзакции, контракты данных и экспорт. |
| [`run_rpd.py`](run_rpd.py), [`run_course.py`](run_course.py), [`run_science.py`](run_science.py) | Отдельные CLI для одной РПД, комплекта дисциплин и поиска свежих публикаций. `run_course.py` вызывает `run_rpd.py` для каждой выбранной дисциплины. |

## 2. Сбор и парсинг

### Источники и инструменты

| Поток | Источники | Механизм |
| --- | --- | --- |
| Модель деятельности | Загруженные профстандарты, вакансии, документы работодателей, экспертные материалы, исследования, РПД и прогнозы. Голоса поступают из анкеты в `/expert`. | `read_document()` читает TXT и Markdown как UTF-8, DOCX через `zipfile` и `ElementTree`, PDF через `pypdf`. `parse_vacancies()` читает JSON или CSV и возвращает `VacancyRow`. [`activity/documents.py`](activity/documents.py) · [`apps/expert_survey.py`](apps/expert_survey.py) |
| Векторный поиск для курса | Индексы Yandex AI Studio. `business` запрашивает `Priklad` и `HH`, `books` — `Books`, `university` — `RPD` и `Books`. Методики интервью могут поступать из индекса `Interview` и файлов в `skills/interview_methods/`. | `YandexEvidenceClient` вызывает поиск по Vector Stores через OpenAI SDK с адресом Yandex AI Studio. Для генерации структурированного ответа `YandexModelClient` использует Responses API. [`orchestration/clients.py`](orchestration/clients.py) · [`orchestration/yandex_calls.py`](orchestration/yandex_calls.py) · [`orchestration/graph.py`](orchestration/graph.py) |
| Вакансии для Business | Открытый API «Работа в России» и карьерный сайт Яндекса. Дополнительно — локальный SQLite-снимок Работа.ру через `RABOTA_IT_DATABASE`. | `PublicVacancySearch` делает HTTP-запросы через `httpx.AsyncClient`, разбирает JSON Роструда и HTML/JSON-LD карьерных страниц через `HTMLParser`. `python -m rabota_it` импортирует JSON/NDJSON или синхронизирует полный снимок с разрешённого HTTPS-адреса. [`orchestration/vacancy_search.py`](orchestration/vacancy_search.py) · [`orchestration/rabota_business.py`](orchestration/rabota_business.py) · [`rabota_it/service.py`](rabota_it/service.py) |
| Публикации и учебная литература | Science ищет метаданные свежих публикаций в Crossref и arXiv. Подбор литературы использует локальный каталог, OpenAlex, Crossref, КиберЛенинку и МЦНМО. Опциональные адаптеры используют Semantic Scholar и Yandex Search для академических сайтов и ЭБС. | HTTP через `httpx`, JSON, XML, HTML и JSON-LD. `PdfValidator` проверяет тип, сигнатуру и размер PDF, а `pypdf` читает метаданные и первые страницы при углублённой проверке. [`science_literature.py`](science_literature.py) · [`literature_parser.py`](literature_parser.py) |

Загрузка начинается из кабинета, CLI или фонового процесса. Внешние адаптеры получают данные прямыми HTTP-запросами, а загрузки кабинета передают файлы парсерам как байты.

### Ошибки, лимиты и недоступность

- **Файлы модели.** `read_document()` ограничивает загрузку 20 МБ и PDF 300 страницами, защищённый PDF отклоняется. `parse_vacancies()` проверяет наличие работодателя, названия и текста, поддерживает даты `YYYY-MM-DD` и `DD.MM.YYYY`. Для файлов, прикреплённых к правке курса, отдельный `read_attachment()` ограничивает файл 10 МБ и сохраняет выдержку до 3000 символов. [`activity/documents.py`](activity/documents.py)
- **Вызовы Yandex и часть научных запросов.** `Resilience.call()` ограничивает число попыток и общий бюджет времени, учитывает `Retry-After` и повторяет временные сбои, включая HTTP `429`, `500`, `502`, `503`, `504`. После серии сбоев выключатель временно приостанавливает запросы к операции. При временной недоступности `search_evidence()` может вернуть проверенный снимок. Срок для `HH` и `Priklad` — сутки, для остальных индексов Yandex — семь дней, для снимков поиска статей — шесть часов. Ошибки `401`, `403` и `404` фиксируют запрет на использование более старого снимка. Отказ обязательного индекса `RPD` без пригодного снимка останавливает сбор по курсу, а недоступность опционального источника даёт примечание. [`orchestration/resilience.py`](orchestration/resilience.py) · [`orchestration/evidence_cache.py`](orchestration/evidence_cache.py) · [`orchestration/yandex_calls.py`](orchestration/yandex_calls.py)
- **Открытый веб.** Поиск вакансий ограничен 45-дневным окном, временем и размером ответа. Если часть запросов не выполнена, адаптер возвращает собранные карточки с примечанием. Для сравнения периодов используется полная выборка одного поставщика. Парсер литературы ограничивает параллельность по хосту, задаёт тайм-аут на источник, делает до двух повторов по умолчанию и проверяет HTTPS-адрес по списку академических доменов, включая адреса перенаправления. [`orchestration/vacancy_search.py`](orchestration/vacancy_search.py) · [`literature_parser.py`](literature_parser.py)
- **Снимок Работа.ру.** `sync()` отправляет `If-None-Match` и `If-Modified-Since` для прежнего адреса, записывает `Retry-After` при ошибке и сохраняет прежний набор вакансий до получения валидной полной выгрузки. Повторный запуск контролируется интервалом, который по умолчанию составляет 900 секунд. [`rabota_it/service.py`](rabota_it/service.py)

## 3. Преобразование данных (ETL)

### Модель деятельности

1. `add_source()` сохраняет текст, тип, происхождение и даты. Хеш текста вместе с профессией, типом и ключом происхождения используется для обнаружения повторного импорта.
2. `extract_source()` вызывает `parse_standard()` для профстандарта и `parse_lines()` для остальных источников. Правила распознают разделы стандарта, строки с действиями и инструменты по словарю навыков. При необходимости и наличии настройки `LlmExtractor` разбирает свободный текст порциями и кэширует ответ по тексту, профессии, модели и версии промпта. Сбой экстрактора сохраняет результаты правил и исходный текст с отметкой об ошибке.
3. `verify()` проверяет цитату по нормализованному тексту источника, тип и заполненность утверждения. Отклонённые записи остаются в БД с причиной. `link_claims()` переводит пригодные утверждения в пункты модели по `canonical_key`, связывает задачи с функциями профстандарта или сопоставляет по содержанию. Очередь методиста показывает дубли, задачи без функции и варианты формулировок.
4. `expert_cards()` выдаёт экспертам задачи и контрольные карточки. `save_vote()` пишет раунд, решение, важность и прогноз с привязкой к версии пункта. `assess()` оценивает надёжность по чужим задачам, ответам на дубли, времени и доле одинаковых карточек. При необходимости методист запускает второй раунд.
5. `engine.build()` рассчитывает поддержку источниками, долю работодателей и экспертные метрики, включая интервал Вильсона. Из них получает статус, тренд, приоритет и обоснование. `build_version()` сохраняет модель целиком и разницу с предыдущей версией. `program.analyse()` сопоставляет задачи с темами, результатами и заданиями дисциплин, учитывает ручные связи и рассчитывает рекомендации и баланс ЗЕТ.

[`activity/store.py`](activity/store.py) · [`activity/extract.py`](activity/extract.py) · [`activity/experts.py`](activity/experts.py) · [`activity/engine.py`](activity/engine.py) · [`activity/program.py`](activity/program.py) · [`config/activity_model.yaml`](config/activity_model.yaml)

### Курс и РПД

- `search_query()` строит запрос из названия, профессии, ручных дисциплин и известных задач. `filter_fragments()` отсекает оглавления, списки литературы, таблицы трудоёмкости и фрагменты с низкой близостью. Открытые вакансии дедуплицируются по URL и нормализованной паре «работодатель и должность».
- `activity_from_snapshot()` превращает покрытые дисциплиной задачи сохранённой модели в `AppliedActivityModel` и записи `SourceRecord` типа `ActivityModel`. Без снимка `formalize()` может собрать профиль из источников курса, а при пробелах граф запрашивает экспертный ответ. Найденные цитаты, ссылки и экспертные утверждения проходят проверки по исходному реестру.
- `YandexModelClient` формирует типизированный запрос и проверяет ответ через Pydantic. Уменьшение запроса ограничивает контекст. Граф генерирует дисциплины отдельными порциями и при сбое может сохранить шаблонную дисциплину с `generated_by="outline"` и причиной.
- Обоснования дисциплин сверяются по источникам, литература фильтруется по релевантности и признакам издания, дубли сопоставляются по DOI, ISBN, адресу и сходству названий. Итоговый экспорт каждой РПД проходит проверку по `final_schema.json`.

[`orchestration/relevance_filter.py`](orchestration/relevance_filter.py) · [`activity/rpd_bridge.py`](activity/rpd_bridge.py) · [`orchestration/graph.py`](orchestration/graph.py) · [`domain/schemas.py`](domain/schemas.py) · [`domain/export.py`](domain/export.py)

## 4. Хранение и форматы

Основная БД приложения задаётся `APP_DATABASE_URL`. PostgreSQL используется по умолчанию, файловый SQLite подходит для локального запуска. SQLAlchemy описывает структурированные поля через `JsonType`, который использует JSONB в PostgreSQL и JSON в SQLite. Alembic управляет схемой.

| Стадия | Хранилище и контракт |
| --- | --- |
| Файл вакансий для модели | CSV по [`templates/activity_vacancies.csv`](templates/activity_vacancies.csv) либо JSON-массив или объект с `vacancies` / `items`. Для рыночных навыков курса используется отдельный контракт `MarketDataset` и [`templates/market_data.json`](templates/market_data.json). |
| Сырьё и утверждения | `activity_sources` хранит текст, метаданные, `origin_key` и `content_hash`. В `activity_claims` лежат текст утверждения, цитата, `quote_ok`, `foreign_role` и причина отклонения. |
| Оригиналы файлов экрана «Источники» | При включённом S3 таблица `source_uploads` хранит профессию, SHA-256 исходных байтов, имя файла и признак готовности. Объект лежит в бакете под ключом `activity/<profession_id>/<sha256>`. [Настройка архива](README.md#архив-оригиналов-в-s3) |
| Пункты, оценки и версия модели | `activity_items`, `claim_links` и `item_links` связывают утверждения, задачи и знания. `expert_votes` хранит оценки. `model_versions.content` содержит снимок, `item_metrics` — показатели задачи для версии. |
| Образовательная программа | `programs.target_professions` задаёт профессии и их веса. `program_disciplines.content` хранит темы, результаты и задания. `discipline_links` хранит ручные связи, `recommendations` — расчёт и решение методиста. |
| Курс | `courses.course_meta` хранит параметры и при наличии `activity_model`. `sources.record` содержит `SourceRecord` с ключом `(course_id, source_id)`. `course_versions.content` хранит программу, деятельность, обоснования и результаты анализа. `courses` указывает на активную и черновую версии. |
| Очередь, кэш и диагностика | `workflow_commands` хранит задания и их состояние, `model_calls` — этап, модель, время, токены и результат вызова. `activity_extraction_cache` хранит ответы экстрактора, `evidence_snapshots` — временные снимки внешних данных. |
| Возобновление графа курса | Контрольные точки LangGraph используют `CHECKPOINT_URL`. При пустом значении контрольные точки сохраняются в основной БД PostgreSQL или в отдельном файле `data/checkpoints.sqlite` при локальном запуске на SQLite. |
| Выгрузка | Модель деятельности экспортируется в HTML, Markdown и JSON через кабинет. ZIP утверждённого курса содержит `course.json`, `sources.json`, `course-report.html` и отдельные РПД в JSON и HTML. |

[`storage/activity_models.py`](storage/activity_models.py) · [`storage/models.py`](storage/models.py) · [`storage/evidence_snapshots.py`](storage/evidence_snapshots.py) · [`orchestration/checkpointer.py`](orchestration/checkpointer.py) · [`apps/head_app.py`](apps/head_app.py)

Пример входной выгрузки для `parse_vacancies()` с вымышленными данными.

```json
{
  "vacancies": [
    {
      "employer": "Пример",
      "title": "Инженер данных",
      "published_at": "2026-11-25",
      "duties": ["Проектировать схемы данных"],
      "requirements": ["Знать SQL"]
    }
  ]
}
```

Фрагмент `model_versions.content`. `functions[].tasks` содержит идентификаторы, по которым читается словарь `tasks`. В полной записи задачи также есть метрики, обоснование и цитаты.

```json
{
  "version": 1,
  "as_of": "2026-12-01",
  "functions": [
    {"id": "f1", "name": "Проектирование систем данных", "tasks": ["t1"]}
  ],
  "tasks": {
    "t1": {
      "id": "t1",
      "name": "Проектирует схемы данных",
      "function_id": "f1",
      "status": "confirmed",
      "trend": "stable",
      "priority": 4
    }
  }
}
```

## 5. Жизненный цикл

### Описание деятельности

```text
Методист создаёт профессию и загружает источники
  -> add_source() и extract_source() сохраняют текст, цитаты и результаты проверки
  -> link_claims() сопоставляет утверждения и связывает задачи с функциями
  -> build_version() формирует первичную модель
  -> эксперты отвечают на карточки, методист уточняет разметку и пересчитывает модель
  -> новая версия описания деятельности доступна в кабинете и экспорте
  -> по версии считаются рекомендации или создаётся снимок задач дисциплины
```

`scripts.seed_activity_demo` проходит этот путь на синтетических источниках, создаёт несколько профессий и образовательную программу. Экран «Очередь методиста» показывает правки разметки, а `activity_merge_log` хранит их историю. [`scripts/seed_activity_demo.py`](scripts/seed_activity_demo.py) · [`apps/head_app.py`](apps/head_app.py)

### Курс на основе модели или своих источников

1. `storage.portal.create_course()` атомарно создаёт курс и команду `create`. При запуске из дисциплины `apps.teacher_programs.create_rpd()` записывает снимок в `course_meta.activity_model`, если в снимке есть задачи.
2. `process_next()` под блокировкой выбирает старейшую команду `pending`. `execute()` запускает граф с состоянием курса или возобновляет контрольную точку по командам `resume` и `review`.
3. В графе параллельно работают `business`, `science`, `books` и `university`. Затем идут `relevance` → `formalize` → `university_audit` → `gap_analysis`. При необходимости граф приостанавливается для интервью. Ответ эксперта запускает `factcheck`, после которого граф уточняет профиль или продолжает проектирование. Методист может закрыть интервью и собрать черновик по имеющимся материалам.
4. После `design` идут `business_audit`, `subject_rationale`, `literature`, `apply_source_weights` и `lifespan_assessment`. `persist_review` сохраняет черновик и источники, `review` ждёт решение. Правки возвращают граф к проектированию, пересчёту весов или пересмотру обоснований в зависимости от действия.
5. После утверждения версия становится активной и доступна для ZIP-экспорта. `next_audit_at` устанавливается через 270 дней. Планировщик проверяет очередь аудита каждые 300 секунд и создаёт `relevance`. Если обновление не требуется, граф переносит дату проверки. Если требуется, сохраняет новый черновик для рассмотрения.

[`storage/portal.py`](storage/portal.py) · [`apps/teacher_programs.py`](apps/teacher_programs.py) · [`workers/course_worker.py`](workers/course_worker.py) · [`orchestration/graph.py`](orchestration/graph.py) · [`storage/workflow.py`](storage/workflow.py)

## 6. Стек и локальный запуск

Контейнер проекта построен на **Python 3.11**. Ключевые пакеты — Streamlit, LangGraph и его SQLite/PostgreSQL checkpointers, SQLAlchemy AsyncIO, `psycopg` и `aiosqlite`, Alembic, Pydantic и `pydantic-settings`, OpenAI SDK, `httpx`, `pypdf`, PyYAML и `jsonschema`. Диапазоны версий заданы в [`requirements.txt`](requirements.txt).

### Демо модели на SQLite

Выполните из корня проекта в PowerShell. Команды создают окружение и копируют шаблоны для первой настройки.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force data | Out-Null
if (-not (Test-Path data\local_users.txt)) {
    Copy-Item local_users.example.txt data\local_users.txt
}
.\.venv\Scripts\python.exe -c "from secrets import token_hex; print(token_hex(32))"
```

Укажите в `.env` настройки демо. Подставьте значение секрета, полученное предыдущей командой. Для входа из демофайла оставьте `TEACHERS_INDEX_ID`, `EXPERTS_INDEX_ID` и `USER_DATABASE_URL` пустыми.

```dotenv
APP_ENV=development
APP_DATABASE_URL=sqlite+aiosqlite:///data/activity-demo.sqlite
CHECKPOINT_URL=
LOCAL_USERS_FILE=data/local_users.txt
SESSION_SIGNING_KEY=<сгенерированный секрет>
PUBLIC_ORIGIN=http://localhost:8080
```

```powershell
.\.venv\Scripts\python.exe -m scripts.seed_activity_demo
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Откройте `http://localhost:8080/teacher` и войдите как `head@demo.local`. Пароли демо и логин эксперта указаны в [`local_users.example.txt`](local_users.example.txt). Откройте «Управление программами» → «Модель деятельности». Демо использует подготовленные источники и голоса и запускается с пустыми настройками Yandex. `seed_activity_demo` сам подготавливает схему новой базы. Флаг `--reset` пересоздаёт записи с признаком `is_demo`.

### Веб-пайплайн курсов и тесты

- Для воркера заполните `YANDEX_API_KEY`, `YANDEX_FOLDER_ID`, `YANDEX_MODEL_URI` и `YANDEX_VECTOR_STORE_ID_RPD`. `python check_yandex_indexes.py --check-model` проверяет индексы и вызов модели. Опциональные индексы и модели перечислены в [`.env.example`](.env.example). Для PostgreSQL укажите `APP_DATABASE_URL` и выполните `python -m alembic upgrade head`.
- Оставьте Streamlit в одном терминале, во втором запустите `python -m workers.course_worker`, а для повторного аудита в третьем — `python -m workers.relevance_scheduler`. Используйте Python из той же `.venv` во всех терминалах. Без работающего воркера команда нового курса остаётся в `workflow_commands`.
- Для контейнерного запуска заполните `.env` и выполните `docker compose up -d --build --wait`. Compose запускает PostgreSQL, миграции, веб-приложение, воркер и планировщик. Снаружи доступен только порт `8080`. Для входа настройте рабочие справочники пользователей, так как Compose задаёт `APP_ENV=production`. [`compose.yaml`](compose.yaml) · [`WEB_APP.md`](WEB_APP.md)
- Запустите проверки командой `python -m unittest discover -s tests`. Для сквозного демо начните с `tests/test_activity_model.py`, для передачи задач в курс — с `tests/test_activity_rpd.py`, для сохранения и возобновления курса — с `tests/test_portals.py`. Интеграционный тест миграции использует `RPD_TEST_POSTGRES_URL` и пропускается без этой переменной.
