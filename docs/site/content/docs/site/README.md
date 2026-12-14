# Атлас текстур

Атлас — локальный сайт исследовательской книги. Для его сборки
необходим Python 3.10 или новее и зависимости, перечисленные
в `docs/site/requirements.txt`.

Все команды выполняются в корне проекта, где находятся
`README.md` и папка `docs/`.

## 1. Установка зависимостей

Выполняется один раз перед первым запуском сайта.

### Linux и macOS

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r docs/site/requirements.txt
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r docs/site/requirements.txt
```

## 2. Сборка и запуск сайта

### Linux и macOS

```bash
./.venv/bin/python docs/site/build.py
./.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory docs/site/dist
```

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe docs/site/build.py
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory docs/site/dist
```

После запуска сервера откройте
[Атлас в браузере](http://127.0.0.1:8765/).

Для работы сайта терминал с сервером должен оставаться открытым.
Для остановки сервера нажмите `Ctrl+C`.

Готовую сборку также можно открыть без запуска сервера,
открыв файл [`dist/index.html`](dist/index.html) в браузере.

## 3. Редактирование сайта

| Что изменить | Где редактировать |
|---|---|
| Текст глав, заголовки и примеры | Markdown-файлы в [docs/book/](../book/README.md) |
| Справочники | [docs/reference/](../reference/README.md) |
| Оглавление проекта | [docs/README.md](../README.md) |
| Главная страница | `docs/site/ui/home.html` |
| Стили и оформление | `docs/site/ui/site.css` |
| Поиск, граф и интерактивность | `docs/site/ui/site.js` |

Заголовок первого уровня в Markdown-файле главы определяет
её название в меню, карточках и поиске.

## 4. Пересборка сайта

После внесения изменений необходимо пересобрать сайт.
Предусмотрено два режима сборки:

| Режим | Когда использовать |
|---|---|
| Обычная сборка (`build.py`) | После изменения шаблонов, стилей и интерфейса. Использует сохранённые материалы из `docs/site/content/` и не требует наличия локальных данных проекта. |
| Сборка с обновлением материалов (`build.py --refresh`) | После изменения глав, справочников или отчётов. Обновляет материалы сайта из исходных файлов проекта. |

Обе команды работают с файлами публичного релиза. Сборка с `--refresh` также обновляет ссылки в графе документации. Локальные датасеты, журналы и исходные таблицы PyAFBF не входят в сборку.

### Команды пересборки

**Linux и macOS**

```bash
# Обычная сборка
./.venv/bin/python docs/site/build.py

# Сборка с обновлением материалов
./.venv/bin/python docs/site/build.py --refresh
```

**Windows PowerShell**

```powershell
# Обычная сборка
.\.venv\Scripts\python.exe docs/site/build.py

# Сборка с обновлением материалов
.\.venv\Scripts\python.exe docs/site/build.py --refresh
```

Результат сборки сохраняется в `docs/site/dist/`.

Если сервер уже запущен, выполните пересборку в отдельном
терминале и обновите страницу в браузере. Перезапускать
сервер не требуется.

> Не редактируйте файлы в `docs/site/dist/` напрямую:
> они перезаписываются при каждой сборке. Все изменения
> необходимо вносить в исходные файлы проекта.