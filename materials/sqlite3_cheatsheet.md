# SQLite3: шпаргалка

Работа с SQLite из Python: подключение, запись DataFrame в таблицу, чтение запросами. 

---

## 1. Подключение

```python
import sqlite3
from pathlib import Path

db_path = Path(__file__).parent / 'data' / 'mydata.db'

if not db_path.exists():
    print(f'Ошибка: файл базы не найден: {db_path}')
    raise SystemExit(1)

conn = sqlite3.connect(db_path)
```


---

## 2. Запись DataFrame в таблицу (to_sql)

```python
import pandas as pd

df = pd.read_csv('observations.txt', header=None, names=column_names)
# ... добавили вычисляемую колонку is_alert ...

conn = sqlite3.connect(db_path)

df.to_sql(
    'observations',          # имя таблицы
    conn,
    if_exists='replace',     # replace: пересоздать таблицу заново
    index_label='id'         # индекс DataFrame сохранится как колонка id
)

conn.close()
```

Параметры `if_exists`:
- `'fail'` — ошибка, если таблица уже существует;
- `'replace'` — удалить и создать заново (повторный запуск импорта даёт одинаковую базу);
- `'append'` — дописать к существующим строкам (осторожно: повторный запуск задублирует данные).

---

## 3. Чтение из базы (read_sql)

```python
df = pd.read_sql('SELECT * FROM observations', conn)
df = pd.read_sql('SELECT * FROM observations WHERE is_alert = 1 LIMIT 10', conn)
summary = pd.read_sql(
    'SELECT is_alert, COUNT(*) AS cnt FROM observations GROUP BY is_alert',
    conn
)
print(f'Загружено {len(df)} строк')
```

---

## 4. Курсор и выполнение запросов

```python
cursor = conn.cursor()

cursor.execute('SELECT COUNT(*) FROM observations')
count = cursor.fetchone()[0]

rows = cursor.execute(
    'SELECT id, sensor, value FROM observations LIMIT 5'
).fetchall()
```

`fetchone()` — одна строка; `fetchall()` — все оставшиеся. Для pandas-пайплайна чаще удобнее `read_sql` — сразу DataFrame.

---

## 5. Изучение схемы: PRAGMA

```python
cursor.execute("PRAGMA table_info(observations)")
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
```

Проверить структуру созданной таблицы после импорта — полезная привычка: колонки, их порядок и типы.

---

## 6. Закрытие соединения

```python
conn.close()
```

`with sqlite3.connect(db_path) as conn:` закрывает **транзакцию**, но не соединение — открыл один раз, закрыл в конце работы скрипта. В пайплайне: подключился → запросы → `close()`.
