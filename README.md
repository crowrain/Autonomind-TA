# Autonomind TA

**LLM Commander for Total Annihilation** — исследовательский проект автономного управления игрой через Open Annihilation.

В текущих сценариях выживания ARM модель регулирует четыре параметра. Контроллер выбирает постройки, состав армии и цели. Цель v2 — передать модели выбор стратегических задач и измерить эффект в парных матчах, сохранив детерминированное исполнение.

## Документация

- [Целевая архитектура v2](docs/architecture.md) — модель мира, стратегический план и исполнение.
- [План перехода](docs/migration-v2.md) — эксперименты, критерии допуска и откат.
- [Этапы 0–1 миграции v2](docs/experiments/stage-0-1-baseline-2026-12-28.md) — фиксация состояния rev15, анализатор журналов, раннер парной серии и пробная пара Ice Scream 4243.
- [Этапы 2–3–5–6 миграции v2](docs/experiments/v2-stages-2-3-5-6-2026-12-28.md) — модель мира, контекст, контракт плана, валидатор, арбитр и движок с LLM-планировщиком (`--engine v2`, обратимо).
- [Отклонения планов LLM в v2](docs/experiments/v2-plan-rejections-2026-12-28.md) — диагностика дым-журналов (каталог, бюджет строителей, TTL и темп), исправления PR #80 и контрольный бой v2 с настоящей моделью.
- [Исходный проект MVP](docs/architecture-v1.md) — история решений.
- [Планировщик LLM](docs/llm.md) — настройка, безопасные границы и проверка.
- [Сравнение Qwen3 и Qwen4](docs/experiments/llm-qwen3-vs-basalt.md) — первые парные матчи и одинаковые контексты.
- [Авиационный бой с LLM](docs/experiments/llm-air-battle.md) — трёхseedовая серия Qwen3/Qwen4 и контроль baseline.
- [Baseline без LLM](docs/baseline.md) — фиксированная стратегия, настройки, запись и повтор матча.
- [Выживание: оборона и нападение](docs/survival.md) — два сценария ARM с детерминированным или LLM-планировщиком и справочником Core Prime.
- [Первый автономный бой](docs/first-battle.md) — запуск, стратегия и ограничения.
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

## Детерминированный baseline

```sh
python3 -m autonomind.baseline record --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --config examples/baseline.json \
  --ticks 120 --chunks 50 --sample-ticks 30 --output runs/baseline.jsonl
python3 -m autonomind.baseline replay --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --source runs/baseline.jsonl \
  --ticks 120 --chunks 50 --sample-ticks 30 --output runs/baseline-replay.jsonl
```

Baseline работает без LLM: развивает экономику, строит фабрику, производит строителей и боевые юниты, разведывает карту, защищает командира и атакует доступные цели. Повтор сверяет конфигурацию, отпечатки OA и игровых данных и весь журнал. Это экспериментальная реализация этапа 2, проверенная прогоном и повтором на реальном OA, но ещё не подтверждённая полными матчами до победы или поражения. Параметры и обработка сбоев описаны в [документации baseline](docs/baseline.md).

## Журнал эксперимента

```sh
python3 -m autonomind.experiment record --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --output runs/record.jsonl
python3 -m autonomind.experiment replay --oa-bin /path/to/open-annihilation \
  --game-dir /path/to/TA-game-data --source runs/record.jsonl --output runs/replay.jsonl
```

Повтор проверяет сценарий перемещения командира и сравнивает журнал; произвольные записи команд пока не воспроизводятся. Для сводки или сравнения журналов без запуска игры используйте `python3 -m autonomind.report runs/record.jsonl runs/replay.jsonl`. Формат сценария, отчёт и ограничения описаны в [документации эксперимента](docs/experiment.md).
