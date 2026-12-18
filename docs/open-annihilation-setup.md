# Open Annihilation: headless и MCP

Проверено на Ubuntu 24.04 x86-64 с официальным Linux-релизом Open Annihilation v0.9.7 и данными TA 3.1. Игровые файлы в репозиторий не добавляются.

## Запуск

Распакуйте официальный релиз Open Annihilation и задайте `OA_BIN` и `TA_GAME_DIR` соответственно пути к исполняемому файлу и каталогу установленных данных игры. Запуск для MCP-клиента через stdin/stdout:

```sh
SDL_VIDEO_DRIVER=dummy SDL_AUDIO_DRIVER=dummy \
  "$OA_BIN" --game-dir "$TA_GAME_DIR" \
  --mcp --mcp-clock stepped --skip-intro --mute
```

Stdin/stdout заняты протоколом MCP. Процесс должен запускать клиент, который выполняет `initialize`, отправляет `notifications/initialized` и вызывает инструменты. Не передавайте `--headless-check` вместе с `--mcp`: первый режим использует отдельный цикл.

## Проверка 0.9.7

На программном SDL-видеодрайвере проверены открытие меню, переход в Skirmish, чтение командира и экономики и продвижение матча командой `clock.step`. Из стартовой позиции был выдан приказ перемещения; после 120 тиков командир сместился. Отдельно запущен матч двух встроенных ботов на Painted Desert с seed 4242 и лимитом 300 тиков.

В этой проверке `orders.issue` в пошаговом режиме ждал применения и сам по себе не отвечал до продвижения симуляции. Клиент отправил запрос `orders.issue`, затем, не дожидаясь его ответа, запрос `clock.step`, и дождался обоих ответов по их JSON-RPC ID. Приказ был применён на тике 1. Клиент должен учитывать такое поведение и проверять его на закреплённой версии OA.

Полный агент Autonomind TA, обработка ошибок и интеграция с LLM ещё не реализованы.

## Источники

- [Документация MCP Open Annihilation](https://github.com/open-annihilation/open-annihilation/blob/main/docs/mcp.md)
- [Установка Open Annihilation на Linux](https://github.com/open-annihilation/open-annihilation/blob/main/docs/installation/linux.md)
