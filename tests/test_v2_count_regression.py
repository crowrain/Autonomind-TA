"""B.1 regression: the recorded rejections of the fix2/fix1 control series.

The fix2 control series (2026-12-28, code 05b5c0663ef9) rejected 41 plans
whole with ``construction_count_out_of_range``: 40 plans carried targets of
9..13 -- legitimate TARGET totals whose deficits fit the builder budget -- and
1 plan carried zero-count entries.  B.1 separates the allowed target total
(1..MAX_CONSTRUCTION_TARGET) from the new-work budget, so these recorded
rejections are re-validated here against the new scheme with the coverage the
context offered at request time (the fixtures under tests/data are the
reconstruction; see their ``reconstruction_notes`` for the limits: coverage at
request vs arrival, salvaged proposal excerpts).

The 53 fix1 ``insufficient_builders`` rejections are re-checked too: the
deficit rule B.1 keeps unchanged must still fit all of them (fix2 report
section 2.3: 53/53 fit ``builders_now x 4``).
"""

import json
import unittest
from pathlib import Path

from autonomind.v2plan import (ConstructionCoverage, PlanError,
                               validate_plan)

DATA = Path(__file__).parent / "data"

#: Valid plan skeleton the salvaged construction entries are wrapped in for
#: re-validation (schema-level; the catalogue is game data and is not part of
#: the repository, so type/side checks stay off -- the count and budget
#: questions are what the fixtures record).
def _wrap(entries):
    return {
        "version": 2,
        "phase": "development",
        "objective": "economic_superiority",
        "priorities": {"economy": 40, "defense": 20, "army": 30, "recon": 10},
        "commander": {"mode": "protected", "allow_expansion": True},
        "construction": entries,
        "production": {"anti_air": 0, "ground_combat": 100, "constructors": 0},
        "army": {"stance": "defensive", "reserve_percent": 50,
                 "allow_counterattack": False},
        "replan_on": ["plan_expired"],
    }


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class Fix2CountRejectionTests(unittest.TestCase):
    """The 41 count_out_of_range rejections under the new target semantics."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = _load("fixture_v2_count_rejections.json")
        cls.cases = cls.fixture["cases"]

    def test_framing_40_above_8_and_1_zero(self):
        above8 = [c for c in self.cases
                  if any((e.get("count") or 0) > 8 for e in c["entries"])]
        zeros = [c for c in self.cases
                 if any((e.get("count") or 0) == 0 for e in c["entries"])]
        self.assertEqual(len(self.cases), 41)
        self.assertEqual(len(above8), 40)
        self.assertEqual(len(zeros), 1)
        self.assertFalse(set(id(c) for c in above8) & set(id(c) for c in zeros))

    def test_breakdown_under_the_new_scheme(self):
        accepted, insufficient, zeroed, other = [], [], [], []
        for case in self.cases:
            coverage_info = case.get("coverage_at_request") or {}
            coverage = ConstructionCoverage.from_by_type(
                coverage_info.get("covered_by_type") or {})
            builders = coverage_info.get("max_new_count")
            builders_available = (builders // 4) if isinstance(builders, int) else None
            try:
                validate_plan(_wrap(case["entries"]), builders_available=builders_available,
                              coverage=coverage)
                accepted.append(case)
            except PlanError as error:
                if error.reason == "insufficient_builders":
                    insufficient.append((case, error))
                elif error.reason == "construction_count_zero":
                    zeroed.append(case)
                else:
                    other.append((case, error.reason))
        self.assertEqual(other, [], f"unexpected rejection reasons: {other}")
        # The honest breakdown: the old cap falsely rejected the plans whose
        # deficit fits; the plans that truly exceed the budget are still
        # rejected -- now as insufficient_builders with the deficit detail.
        self.assertEqual(len(accepted), 26)
        self.assertEqual(len(insufficient), 14)
        self.assertEqual(len(zeroed), 1)
        for case, error in insufficient:
            details = error.details or {}
            self.assertIn("new_work_total", details)
            self.assertGreater(details["new_work_total"], details["budget"])

    def test_armsol_target_9_over_8_existing_needs_one_new(self):
        # The task's exact example: 8 ARMSOLAR already covered, target 9 ->
        # one new; the plan must validate against a one-builder budget.
        entries = [{"type": "ARMSOLAR", "zone": "center", "count": 9}]
        coverage = ConstructionCoverage.from_by_type({"ARMSOLAR": 8})
        plan = validate_plan(_wrap(entries), builders_available=1, coverage=coverage)
        self.assertEqual(plan["construction"][0]["count"], 9)
        # ... and with no coverage the same target is 9 new -- over the
        # budget, rejected as insufficient_builders (protection stays on).
        with self.assertRaises(PlanError) as ctx:
            validate_plan(_wrap(entries), builders_available=1,
                          coverage=ConstructionCoverage.from_by_type({}))
        self.assertEqual(ctx.exception.reason, "insufficient_builders")
        self.assertEqual(ctx.exception.details["new_work_total"], 9)


class Fix1InsufficientBuildersTests(unittest.TestCase):
    """The 53 fix1 rejections still fit under the unchanged deficit rule."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = _load("fixture_v2_insufficient_fix1.json")
        cls.cases = cls.fixture["cases"]

    def test_all_53_still_fit_the_budget(self):
        self.assertEqual(len(self.cases), 53)
        over = []
        for case in self.cases:
            coverage = ConstructionCoverage.from_by_type(case["covered_by_type"])
            builders = case.get("builders_now")
            try:
                validate_plan(_wrap(case["entries"]),
                              builders_available=builders, coverage=coverage)
            except PlanError as error:
                if error.reason != "insufficient_builders":
                    over.append((case, error.reason))
                else:
                    over.append((case, "insufficient_builders"))
        self.assertEqual(over, [], f"cases no longer fitting: {over}")

    def test_reconstruction_matches_the_fix2_report(self):
        # fix2 report section 2.3: 53/53 fit; deficit 0..7 at budget 4..8.
        fits = [c for c in self.cases if c["fits"]]
        self.assertEqual(len(fits), 53)
        self.assertTrue(all(c["new_work_total"] <= c["budget"] for c in fits))
        self.assertTrue(all(0 <= c["new_work_total"] <= 7 for c in fits))
        self.assertTrue(all(c["budget"] in (4, 8) for c in fits))


if __name__ == "__main__":
    unittest.main()