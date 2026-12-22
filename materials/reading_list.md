# Список материалов для изучения

Ресурсы по Python-инженерии для пайплайнов: модули, пути, обработка ошибок, документация, SQLite и инференс PyTorch. 

---

## Python: скрипты, пути, документация

- **Нейросети и глубокое обучение, глава 3 (Хабр)** — https://habr.com/ru/articles/459816/
  Не про скрипты, но лучший русскоязычный разбор «почему регуляризация помогает» — полезно для понимания того, что твой пайплайн загружает.
- **pathlib — работа с путями (официальная документация Python)** — https://docs.python.org/3/library/pathlib.html
  `Path(__file__).parent`, оператор `/`, `.exists()` — весь инструментарий путей проекта.
- **PEP 257 — соглашения о docstring** — https://peps.python.org/pep-0257/
  Канонические правила docstring: структура, что писать в Args/Returns/Raises.
- **typing — аннотации типов (официальная документация Python)** — https://docs.python.org/3/library/typing.html
  Справочник по аннотациям типов для функций.
- **joblib — документация** — https://joblib.readthedocs.io/
  Сохранение и загрузка Python-объектов (scaler, encoder) — `dump` / `load`.

## SQLite и pandas

- **sqlite3 — официальная документация Python** — https://docs.python.org/3/library/sqlite3.html
  Подключение, курсор, транзакции. Внимание к разделу про `connect` — поведение при отсутствии файла.
- **pandas.DataFrame.to_sql** — https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_sql.html
  Запись DataFrame в таблицу: параметры `if_exists`, `index_label`.
- **pandas.read_sql** — https://pandas.pydata.org/docs/reference/api/pandas.read_sql.html
  Чтение SQL-запроса в DataFrame.

## PyTorch: инференс

- **Алгоритм Backpropagation на Python (Хабр)** — https://habr.com/ru/companies/wunderfund/articles/330814/
  Что происходит при прямом и обратном проходе — помогает понимать, почему инференс обходится без градиентов.
- **Переобучение нейросети в машинном обучении (Хабр/Bothub)** — https://habr.com/ru/companies/bothub/articles/989626/
  Почему у твоей модели включён режим `eval()` — что было бы без него.
- **torch.load** — https://pytorch.org/docs/stable/generated/torch.load.html
  Параметры `map_location` и `weights_only` — что они делают.
- **torch.nn.Module** — https://pytorch.org/docs/stable/generated/torch.nn.Module.html
  `state_dict`, `load_state_dict`, `train()` / `eval()` — справочник по жизненному циклу модели.

