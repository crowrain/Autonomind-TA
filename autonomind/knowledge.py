"""Small, versioned Core Prime rules selected for the current player-visible state."""
from __future__ import annotations

from typing import Any


KNOWLEDGE_VERSION = "coreprime-ta-base-5"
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
)


def _energy_fraction(economy: dict[str, Any]) -> float | None:
    item = economy.get("energy", {}) if isinstance(economy, dict) else {}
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

    # Core economy facts apply to every match.
    selected = [RULES[0], RULES[1], RULES[2], RULES[3]]
    if energy_fraction is not None and energy_fraction <= 0.25:
        selected.append(RULES[6])
    if building:
        selected.append(RULES[4])
        selected.append(RULES[7])
        selected.append(RULES[8])
    if style == "defense":
        selected.append(RULES[5])
        selected.extend(RULES[9:11])
    if style in ("defense", "offense"):
        selected.append(RULES[11])
        selected.append(RULES[13])
    if _visible_enemies(observation):
        selected.append(RULES[12])
    return {
        "enabled": True,
        "version": KNOWLEDGE_VERSION,
        "source_checked": KNOWLEDGE_CHECKED,
        "rules": [{"id": rule["id"], "text": rule["text"], "source": rule["source"]}
                  for rule in selected],
    }