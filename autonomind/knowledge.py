"""Small, versioned Core Prime rules selected for the current player-visible state."""
from __future__ import annotations

from typing import Any


KNOWLEDGE_VERSION = "coreprime-ta-base-6"
KNOWLEDGE_CHECKED = "2026-12-20"

RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "cp-ta-metal-extractor-energy",
        "tags": ("economy", "metal", "energy"),
        "text": "Металлоэкстрактор тратит энергию; если в конкретную секунду расход не оплачен, он не добывает металл. Поэтому оценивай доступный запас и изменение ресурсов вместе, а не только число построенных экстракторов.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/metal-extractors/",
    },
    {
        "id": "cp-ta-arm-solar-cost-output",
        "tags": ("economy", "energy", "construction", "metal"),
        "text": "Солнечный коллектор ARM стоит 145 металла и 760 энергии и даёт 20 энергии в секунду. Перед повышением цели оценивай, может ли текущий запас и поток металла оплатить постройку без чрезмерного ущерба другим задачам; сравнивай энергодефицит с ожидаемой мощностью, учитывая задержку строительства.",
        "source": "https://guide.coreprime.net/ru/ta/units/armsolar/",
    },
    {
        "id": "cp-ta-metal-extractor-placement",
        "tags": ("economy", "metal", "placement"),
        "text": "Доход металлоэкстрактора зависит от клеток под его основанием и рассчитывается при установке. Металл в ячейке map.info — приблизительный показатель выбранного участка, а не фактическая добыча и не гарантия оптимальности. Оценивай фактический доход по наблюдаемой экономике после строительства.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/metal-extractors/",
    },
    {
        "id": "cp-ta-building-resource-stall",
        "tags": ("economy", "construction", "energy", "metal"),
        "text": "Ресурсы списываются по мере работы строителя. Если он не может оплатить очередную долю, в этот тик строительство и прирост прочности каркаса останавливаются. Сравнивай запасы, их изменение, текущий заказ и наблюдаемый прогресс; один снимок сам по себе не доказывает нехватку.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/build-power/",
    },
    {
        "id": "cp-ta-building-decay",
        "tags": ("construction", "economy"),
        "text": "Каркас, над которым не работают, начинает распадаться примерно через секунду; металл частично возвращается, потраченная энергия — нет. Не оставляй строительство незавершённым без наблюдаемой причины и не считай выданный приказ завершением постройки.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/build-power/",
    },
    {
        "id": "cp-ta-arm-light-laser-tower",
        "tags": ("defense", "energy"),
        "text": "Лёгкая лазерная башня ARM строится командиром; её лазер расходует энергию при стрельбе. Защиту и энергоснабжение нужно развивать вместе.",
        "source": "https://guide.coreprime.net/ru/ta/units/armllt/",
    },
    {
        "id": "cp-ta-energy-depletion-cascade",
        "tags": ("economy", "energy", "construction", "defense"),
        "text": "Когда запас энергии опустеет, всё замедляется разом: строители и заводы работают лишь настолько, насколько хватает дохода, экстракторы перестают давать металл, лазерные башни — стрелять. Исправляй ресурс, который кончается первым: больше экстракторов для металла, больше солнечных коллекторов или ветрогенераторов для энергии.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#mistakes",
    },
    {
        "id": "cp-ta-commander-strongest-builder",
        "tags": ("construction", "commander"),
        "text": "Командир — самый мощный строитель (300): солнечный коллектор он строит за 8,3 секунды, строительная машина — за 27,7, строительный К-бот — за 41,6. В первые минуты каждая секунда простоя Командира потеряна; ставь его следующие задачи в очередь, чтобы он никогда тебя не ждал.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#first-minutes",
    },
    {
        "id": "cp-ta-builder-help-stacking",
        "tags": ("construction", "builders"),
        "text": "Мощность нескольких строителей над одной постройкой складывается: два строителя завершают задание примерно вдвое быстрее, но и ресурсы тратят вдвое быстрее. Строитель с приказом «Охрана» на заводе помогает, только пока оба ваших запаса заполнены хотя бы на пятую часть.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#economy",
    },
    {
        "id": "cp-ta-defense-placement-faces-enemy",
        "tags": ("defense", "placement"),
        "text": "Первую оборону ставь рядом с экстракторами, обращёнными к противнику. Лёгкая лазерная башня ARM стоит 262 металла и 2546 энергии, Командир строит её за 15,6 секунды, прочность 750, дальность 300. Башня не может двигаться, поэтому не стройте их слишком много: одна башня стоит столько металла, сколько пять лёгких танков.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#scouting-defence",
    },
    {
        "id": "cp-ta-anti-air-response",
        "tags": ("defense", "air"),
        "text": "Как только увидишь вражеские самолёты, строй ПВО: ракетную башню «Защитник» строит строительный юнит всего за 79 металла и 843 энергии, она бьёт по самолётам на дистанции до 700 и наносит им примерно вдвое больше урона. бомбардировщики способны разнести базу, у которой нет ПВО.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#scouting-defence",
    },
    {
        "id": "cp-ta-radar-early-warning",
        "tags": ("scout", "radar"),
        "text": "Радарная вышка стоит 49 металла и 750 энергии, Командир строит её за 3,8 секунды, и она показывает вражеские юниты точками на мини-карте в радиусе до 1440. Ставь её на краю базы пораньше; быстрый разведчик проверяет эти точки, а позже с воздуха ведёт разведку «Глазок» с дальностью обзора 350.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#scouting-defence",
    },
    {
        "id": "cp-ta-concentrated-fire",
        "tags": ("combat", "attack"),
        "text": "Юниты, стреляющие вместе, быстрее уничтожают каждую цель и получают меньше урона; юниты, которые приходят по одному, по одному и гибнут. Собери 10–15 боевых юнитов в точке между базами, веди отряд целиком и выбирай по одной цели; начинай с оборонительных башен, затем экстракторы и солнечные коллекторы: у экстрактора всего 170 прочности, и каждый уничтоженный снижает доход противника.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#first-attack",
    },
    {
        "id": "cp-ta-keep-commander-home",
        "tags": ("commander", "survival", "defense"),
        "text": "Командир силён: 3000 прочности и D-пушка, уничтожающая почти всё с одного выстрела. Но потерять его — значит в большинстве игр проиграть: при гибели он взрывается и наносит 9999 урона в зоне 950. Держи его дома — пусть строит и защищает базу D-пушкой; каждый выстрел D-пушки стоит 400 энергии, и без этой энергии она не выстрелит.",
        "source": "https://guide.coreprime.net/ru/ta/new-players/#mistakes",
    },
    {
        "id": "cp-ta-arm-ck-output-storage",
        "tags": ("economy", "energy", "metal", "construction"),
        "text": "Строительный К-бот ARM производит 8 энергии и 0.25 металла в секунду, хранит 50 энергии и 50 металла, мощь стройки 60 эффективных. Каждый К-бот — мини-электростанция: держать 2-3 их значит и строительная ёмкость, и постоянный энергодоход.",
        "source": "https://guide.coreprime.net/ru/ta/units/armck/",
    },
    {
        "id": "cp-ta-storage-capacity",
        "tags": ("economy", "storage", "energy", "metal"),
        "text": "Базовая ёмкость равна стартовому запасу (минимум 200), достройки её увеличивают: лаборатория К-ботов +100/+100, улучшенная лаборатория К-ботов +200/+200, ARMCK +50/+50; хранилище энергии (240 металла + 2430 энергии) даёт +3000 ёмкости энергии и взрывается при гибели (900 урона, зона 150); хранилище металла (305 металла + 535 энергии) даёт +1000 ёмкости металла. Всё, что сверх ёмкости, теряется каждую секунду.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/income-and-stalls/",
    },
    {
        "id": "cp-ta-metal-synthesizer",
        "tags": ("economy", "metal", "energy"),
        "text": "Синтезатор металла (ARMMAKR/CORMAKR) стоит 0 металла + 687 энергии, потребляет 60 энергии в секунду и производит 1 металл в секунду. Он автоматически выключается, когда запас энергии опускается до 2× запаса металла, и автоматически включается обратно при положительном балансе энергии. Когда металлические залежи исчерпаны, синтезатор преобразует профицит энергии в металл; при недостатке энергетического профицита он бессмысленен.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/power-and-metal-makers/",
    },
    {
        "id": "cp-ta-t2-energy-chain",
        "tags": ("economy", "energy", "construction"),
        "text": "Улучшенную лабораторию К-ботов (2007 металла + 3277 энергии, +200/+200 ёмкости) строит только К-бот; она производит улучшенных К-ботов и T2-строителей. Улучшенный К-бот, строительная машина и строительный самолёт строят термоядерный реактор (5130 металла + 36058 энергии, +1000 энергии в секунду; при гибели взрыв 2000 урона и зона 516 — ставь его в тыл), мохо-шахту и мохо-синтезатор (800 энергии в секунду в 16 металла в секунду).",
        "source": "https://guide.coreprime.net/ru/ta/build-tree/arm/",
    },
    {
        "id": "cp-ta-arm-wind-generator",
        "tags": ("economy", "energy"),
        "text": "Ветрогенератор (ARMWIN) стоит 52 металла + 509 энергии, вырабатывает 30 × скорость ветра / 5000 (максимум 30), ветер меняется случайно каждые 5-14 секунд, а диапазон зависит от карты (на некоторых картах 0). В отличие от солнечных коллекторов, он не отключается огнём противника (солнечные коллекторы сворачиваются на 8 секунд при попадании и не производят ничего). На картах с сильным ветром он эффективнее солнечного коллектора по металлу, но выработка вариативна.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/power-and-metal-makers/",
    },
    {
        "id": "cp-ta-reclaim-static",
        "tags": ("economy", "metal", "construction"),
        "text": "Утилизация деревьев, камней и обломков идёт по фиксированному таймеру (металл + энергия) / 60 + 0.5 секунды, независимо от мощи строителя: дерево даёт около 250 энергии, камень около 100 металла (пример: зелёный мир). Обломки сохраняют 80% стоимости юнита, куча 40%. Утилизация живого юнита возвращает полную стоимость в металле (около 10.7 × стоимость / мощь, секунд) но не возвращает энергию и не оставляет обломков.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/reclaim/",
    },
    {
        "id": "cp-ta-repair-rate",
        "tags": ("construction", "repair"),
        "text": "Все строители чинят с одинаковой скоростью: 30 HP в секунду за 30 энергии в секунду, металл не нужен, скорости складываются; мощь стройки на ремонт не влияет. Ремонт незаконченного юнита вместо этого помогает его постройке (на мощи строителя). Командир самовосстанавливается лишь 3.75 HP в секунду; К-бот делает ту же работу за 67 секунд вместо 9 минут.",
        "source": "https://guide.coreprime.net/ru/ta/mechanics/repair/",
    },
)


def _energy_fraction(economy: dict[str, Any]) -> float | None:
    item = economy.get("energy", {}) if isinstance(economy, dict) else {}
    amount, storage = item.get("amount"), item.get("storage")
    if type(amount) in (int, float) and type(storage) in (int, float) and storage > 0:
        return amount / storage
    return None


def _metal_fraction(economy: dict[str, Any]) -> float | None:
    item = economy.get("metal", {}) if isinstance(economy, dict) else {}
    amount, storage = item.get("amount"), item.get("storage")
    if type(amount) in (int, float) and type(storage) in (int, float) and storage > 0:
        return amount / storage
    return None


def _visible_enemies(observation: dict[str, Any]) -> list[dict[str, Any]]:
    units = observation.get("units")
    if not isinstance(units, list):
        return []
    player = observation.get("player")
    return [unit for unit in units if isinstance(unit, dict) and unit.get("owner") != player]


def relevant_rules(observation: dict[str, Any], policy: Any, *, enabled: bool = True) -> dict[str, Any]:
    """Return concise economy/build/defense facts relevant to this match, with provenance."""
    if not enabled:
        return {"enabled": False, "version": KNOWLEDGE_VERSION, "source_checked": KNOWLEDGE_CHECKED, "rules": []}
    economy = observation.get("economy", {})
    style = getattr(policy, "style", None)
    phase = str(getattr(policy, "phase", ""))
    tasks = getattr(policy, "tasks", {})
    task_active = (getattr(policy, "extra_solar_pending", None) is not None
                   or isinstance(tasks, dict) and any(getattr(task, "status", None) == "assigned"
                                                      for task in tasks.values()))
    building = task_active or phase.startswith("build_")
    energy_fraction = _energy_fraction(economy)
    metal_fraction = _metal_fraction(economy)
    tick = observation.get("tick")

    # Core economy facts apply to every match.
    selected = [RULES[0], RULES[1], RULES[2], RULES[3]]
    if energy_fraction is not None and energy_fraction <= 0.25:
        selected.append(RULES[6])
        selected.append(RULES[18])
    if building:
        selected.append(RULES[4])
        selected.append(RULES[7])
        selected.append(RULES[8])
        selected.append(RULES[14])
        selected.append(RULES[15])
    if style == "defense":
        selected.append(RULES[5])
        selected.extend(RULES[9:11])
    if style in ("defense", "offense"):
        selected.append(RULES[11])
        selected.append(RULES[13])
        selected.append(RULES[19])
        selected.append(RULES[20])
    if metal_fraction is not None and metal_fraction <= 0.30:
        selected.append(RULES[16])
    if type(tick) is int and tick >= 12000:
        selected.append(RULES[17])
    if _visible_enemies(observation):
        selected.append(RULES[12])
    return {
        "enabled": True,
        "version": KNOWLEDGE_VERSION,
        "source_checked": KNOWLEDGE_CHECKED,
        "rules": [{"id": rule["id"], "text": rule["text"], "source": rule["source"]}
                  for rule in selected],
    }
