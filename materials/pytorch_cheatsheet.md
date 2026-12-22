# PyTorch: шпаргалка для пайплайна

Справочник по загрузке модели и инференсу.

---

## 1. Класс модели: тот же, что при обучении

Веса в файле `.pth` — только тензоры параметров. Архитектура не сохраняется: её нужно воссоздать кодом, **в точности** как при обучении.

```python
import torch
import torch.nn as nn

# Пример на нейтральной архитектуре — у тебя своя, из прошлого проекта!
class Net(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.h1 = nn.Linear(input_dim, 8)
        self.h2 = nn.Linear(8, 4)
        self.out = nn.Linear(4, 2)     # 2 класса, без softmax

    def forward(self, x):
        x = torch.relu(self.h1(x))
        x = torch.relu(self.h2(x))
        return self.out(x)             # сырые логиты
```

Расхождение архитектуры с обученной моделью даёт `RuntimeError` про несовпадение форм (или, если формы случайно совпали, — молчаливый мусор на выходе).

---

## 2. Загрузка весов

```python
from pathlib import Path

model_path = Path(__file__).parent / 'models' / 'model_weights.pth'

if not model_path.exists():
    print(f'Ошибка: файл весов не найден: {model_path}')
    raise SystemExit(1)

model = Net(input_dim=20)   # то же число признаков, что при обучении
model.load_state_dict(
    torch.load(model_path, map_location='cpu', weights_only=True)
)
model.eval()                # режим инференса
```

- `map_location='cpu'` — загрузить на CPU независимо от того, где обучалась модель
- `weights_only=True` — читает из файла только тензоры весов (безопаснее и строго)
- `model.eval()` — отключает Dropout и переводит модель в режим предсказаний; без него каждый прогон даёт немного разный результат

---

## 3. Инференс: классы и вероятности

```python
import numpy as np

X = torch.tensor(df[features].values, dtype=torch.float32)   # данные — float32

with torch.no_grad():              # градиенты не нужны: экономит память и время
    outputs = model(X)             # (n_samples, 2) — сырые логиты

    predictions = torch.argmax(outputs, dim=1).numpy()      # классы 0/1
    probabilities = torch.softmax(outputs, dim=1).numpy()   # вероятности классов
    attack_prob = probabilities[:, 1]                       # вероятность «атаки»
```

- `torch.no_grad()` — не строит вычислительный граф: инференс быстрее и легче
- `torch.argmax(outputs, dim=1)` — индекс максимального логита = предсказанный класс
- `torch.softmax(outputs, dim=1)` — логиты в вероятности (сумма по строке = 1)
- вероятности нужны там, где важна уверенность модели (например, топ-N по вероятности атаки)

---

## 4. Режимы модели: train() vs eval()

| | `model.train()` | `model.eval()` |
|---|---|---|
| Dropout | активен: нейроны случайно отключаются | отключён: работают все |
| Предсказания | стохастичные при повторе | воспроизводимые |
| Когда | обучение | инференс и оценка |

Проверка на своей модели: два предсказания на одном и том же батче в `eval()` — совпадают; в `train()` — отличаются.

