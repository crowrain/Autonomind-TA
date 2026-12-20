"""Small, versioned Core Prime rules selected for the current player-visible state."""
from __future__ import annotations

from typing import Any


KNOWLEDGE_VERSION = "coreprime-ta-survival-4"
KNOWLEDGE_CHECKED = "2026-12-19"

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
)


def relevant_rules(observation: dict[str, Any], policy: Any, *, enabled: bool = True) -> dict[str, Any]:
    """Return concise economy/build facts relevant to this match, with provenance."""
    if not enabled:
        return {"enabled": False, "version": KNOWLEDGE_VERSION, "source_checked": KNOWLEDGE_CHECKED, "rules": []}
    economy = observation.get("economy", {})
    resources = {}
    for name in ("metal", "energy"):
        item = economy.get(name, {})
        amount = item.get("amount")
        storage = item.get("storage")
        if type(amount) in (int, float):
            resources[name] = amount
        if type(storage) in (int, float) and storage > 0:
            resources[name + "_storage_fraction"] = round(amount / storage, 3) if type(amount) in (int, float) else None

    phase = str(getattr(policy, "phase", ""))
    tasks = getattr(policy, "tasks", {})
    task_active = (getattr(policy, "extra_solar_pending", None) is not None
                   or isinstance(tasks, dict) and any(getattr(task, "status", None) == "assigned"
                                                      for task in tasks.values()))
    selected = [RULES[0], RULES[1], RULES[2], RULES[3]]
    if task_active or phase.startswith("build_"):
        selected.append(RULES[4])
    if getattr(policy, "style", None) == "defense":
        selected.append(RULES[5])
    return {
        "enabled": True,
        "version": KNOWLEDGE_VERSION,
        "source_checked": KNOWLEDGE_CHECKED,
        "rules": [{"id": rule["id"], "text": rule["text"], "source": rule["source"]}
                  for rule in selected],
    }
