"""Integration gates for the v1/v2 engine switch in baseline.py.

The v1 code path must stay unchanged (engine=v1 default); the v2 engine is
record-only, requires a survival scenario, and its journals are checked by
the offline applied-plan replay instead of record-level replay.
"""

import io
import unittest
from contextlib import redirect_stderr
from unittest import mock

from autonomind import baseline


def run_main(argv):
    stderr = io.StringIO()
    with mock.patch("sys.argv", ["baseline"] + argv), redirect_stderr(stderr):
        try:
            code = baseline.main()
        except SystemExit as exit_error:
            code = exit_error.code
    return code, stderr.getvalue()


class EngineSwitchGateTests(unittest.TestCase):
    def test_v2_replay_is_rejected(self):
        code, output = run_main(["replay", "--oa-bin", "x", "--game-dir", "y",
                                 "--output", "z.jsonl", "--source", "w", "--engine", "v2"])
        self.assertEqual(code, 2)
        self.assertIn("--engine v2 is record-only", output)

    def test_v2_requires_a_survival_scenario(self):
        code, output = run_main(["record", "--oa-bin", "x", "--game-dir", "y",
                                 "--output", "z.jsonl", "--engine", "v2"])
        self.assertEqual(code, 2)
        self.assertIn("--engine v2 requires --survival", output)

    def test_v1_is_the_default_and_accepts_its_usual_arguments(self):
        # The v1 default must not introduce new required arguments: parsing
        # succeeds and the run fails later on the missing OA binary, not on
        # the engine switch.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            output = str(Path(folder) / "z.jsonl")
            code, stderr_text = run_main(["record", "--oa-bin", "/nonexistent-oa",
                                          "--game-dir", "/nonexistent-data", "--output", output])
        self.assertNotIn("--engine", stderr_text)
        self.assertIn("failed", stderr_text)  # OA startup fails, CLI parsing passed


if __name__ == "__main__":
    unittest.main()