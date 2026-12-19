# Autonomind TA

**LLM Commander for Total Annihilation** — исследовательский проект автономного управления игрой через Open Annihilation.

LLM определяет стратегию и задачи, а детерминированные контроллеры выполняют приказы, управляют экономикой и армией и следят за игровыми событиями. Агент получает данные в пределах выбранной политики видимости; справочник Core Prime помогает ему учитывать механики игры.

Реализованы проверка интеграции с MCP, запись ограниченных наблюдений и событий пошагового матча, повтор сценария и прототип локального API командного центра. Автономный игровой агент, LLM и браузерный интерфейс ещё не реализованы.

## Документация

- [Архитектура и план разработки](docs/architecture.md) — границы MVP, компоненты, интерфейсы, эксперименты и критерии этапов.
- [Командный центр](docs/command-center.md) — запуск матча, карта, состояние агента и статистика.
- [Установка и проверка OA](docs/open-annihilation-setup.md) — headless и MCP.
- [Этап 0: проверка стенда](docs/stage-0.md) — воспроизводимый сценарий и результаты.
- [Журнал экспериментов](docs/experiment.md) — запись, повтор и политика наблюдений.
- [Open Annihilation MCP](https://github.com/open-annihilation/open-annihilation/blob/main/docs/mcp.md)
- [Справочник Total Annihilation](https://guide.coreprime.net/ru/ta/)

## Проверка на установленной игре

Требуется Python 3.10+ и Open Annihilation 0.9.7 с файлами Total Annihilation 3.1. Запуск из корня проекта:

```sh
mkdir -p runs
python3 -m autonomind --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --chunks 3 --output runs/stage0.json
```

Программа создаёт изолированные настройки, запускает схватку на стандартной карте Canal Crossing, управляет командиром и сохраняет снимки и характеристики стенда. Существующий отчёт не перезаписывается. Проверка не выбирает карту сама: если стандартная карта другая, запуск завершится ошибкой. Подробности и ограничения — в [отчёте этапа 0](docs/stage-0.md).

Проверка кода без игровых данных: `python3 -m unittest discover -s tests -v`.

## Журнал эксперимента

```sh
python3 -m autonomind.experiment record --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --output runs/record.jsonl
python3 -m autonomind.experiment replay --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --source runs/record.jsonl --output runs/replay.jsonl
```

Повтор проверяет сценарий перемещения командира и сравнивает журнал; произвольные записи команд пока не воспроизводятся. Для сводки или сравнения журналов без запуска игры используйте `python3 -m autonomind.report runs/record.jsonl runs/replay.jsonl`. Формат сценария, отчёт и ограничения описаны в [документации эксперимента](docs/experiment.md).
