import json
import tempfile
import unittest
from pathlib import Path

from autonomind.experiment import read_events
from autonomind.journal import Journal, JournalError, load_journal
from autonomind.mcp import MCPError
from autonomind.visibility import (VisibilityError, player_events, player_observation,
                                   speech_events)


def sample():
    status = {"tick": 2, "local_player": 0, "in_match": True, "hidden": "secret",
              "players": [
                  {"slot": 0, "local": True, "economy": {
                      "metal": {"amount": 10, "storage": 100, "secret": 999},
                      "energy": {"amount": 20, "storage": 100}}},
                  {"slot": 1, "local": False, "units": 99, "economy": {"metal": 42}},
              ]}
    units = {"tick": 2, "units": [
        {"id": 1, "owner": 0, "type": "ARMCOM", "position": [0, 0, 0]},
        {"id": 2, "owner": 1, "type": "VISIBLE", "position": [32, 0, 0], "shown": True, "order": "SECRET_ORDER"},
        {"id": 3, "owner": 1, "type": "HIDDEN", "position": [0, 0, 32], "shown": True},
        {"id": 4, "owner": 1, "type": "UNKNOWN", "position": [32, 0, 0], "shown": False},
    ]}
    sight = {"tick": 2, "player": 0, "layer": "sight", "cell": 32, "w": 2, "h": 2,
             "rle": [[2, 1], [2, 0]]}
    radar = {"tick": 2, "player": 0, "contacts": [{"x": 1, "y": 0, "z": 2, "type": "SECRET"}]}
    return status, units, sight, radar


class VisibilityTests(unittest.TestCase):
    def test_only_local_or_directly_visible_units_and_no_enemy_aggregates(self):
        observation = player_observation(*sample())
        self.assertEqual([u["id"] for u in observation["units"]], [1, 2])
        encoded = json.dumps(observation)
        for secret in ("HIDDEN", "UNKNOWN", "SECRET", "999", "players"):
            self.assertNotIn(secret, encoded)

    def test_malformed_or_wrong_visibility_fails_closed(self):
        status, units, sight, radar = sample()
        for changed in ({**sight, "player": 1}, {**sight, "tick": 3},
                        {**sight, "rle": [[3, 1]]}, {**sight, "rle": [[5, 1]]}):
            with self.subTest(changed=changed), self.assertRaises(VisibilityError):
                player_observation(status, units, changed, radar)

    def test_only_known_local_events_and_fields(self):
        events = [{"seq": 1, "event": "unit_idle", "owner": 0, "unit": 1, "secret": 3},
                  {"seq": 2, "event": "unit_idle", "owner": 1, "unit": 2},
                  {"seq": 3, "event": "unknown", "owner": 0, "unit": 1}]
        self.assertEqual(player_events(events, 0), [{"event": "unit_idle", "owner": 0, "unit": 1}])


class JournalTests(unittest.TestCase):
    def test_completed_journal_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            journal = Journal(path)
            journal.append("run_started", {"seed": 1})
            journal.append("run_finished", {"tick": 2})
            journal.close()
            self.assertEqual(len(load_journal(path)), 2)
            with self.assertRaises(FileExistsError):
                Journal(path)

    def test_incomplete_corrupt_and_reordered_journals_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            for body in ('{"seq":1,"kind":"run_started","data":{}}\n',
                         '{broken\n',
                         '{"seq":2,"kind":"run_started","data":{}}\n'):
                path.write_text(body)
                with self.subTest(body=body), self.assertRaises(JournalError):
                    load_journal(path)

    def test_replay_detects_first_difference_before_writing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            expected = [{"seq": 1, "kind": "run_started", "data": {"seed": 1}},
                        {"seq": 2, "kind": "observation", "data": {"tick": 0}},
                        {"seq": 3, "kind": "run_finished", "data": {"tick": 0}}]
            journal = Journal(path, expected)
            journal.append("run_started", {"seed": 1})
            with self.assertRaisesRegex(JournalError, "record 2"):
                journal.append("observation", {"tick": 9})
            journal.append("run_failed", {"error": "diverged"}, verify=False)
            journal.close()
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["kind"] for r in records], ["run_started", "run_failed"])


class EventBufferTests(unittest.IsolatedAsyncioTestCase):
    async def test_dropped_or_missing_events_abort_recording(self):
        class FakeClient:
            async def tool(self, name, args):
                return {"oldest": 5, "next": 6, "events": [{"seq": 5}, {"seq": 6}]}

        with self.assertRaises(MCPError):
            await read_events(FakeClient(), 2, 0)

    async def test_unordered_events_abort_recording(self):
        class FakeClient:
            async def tool(self, name, args):
                return {"oldest": 1, "next": 2, "events": [{"seq": 2}, {"seq": 1}]}

        with self.assertRaises(MCPError):
            await read_events(FakeClient(), 0, 0)

    async def test_read_events_returns_speech_notes_separately(self):
        class FakeClient:
            async def tool(self, name, args):
                return {"oldest": 0, "next": 3, "events": [
                    {"seq": 1, "event": "order_done", "tick": 5, "unit": 1, "owner": 0},
                    {"seq": 2, "event": "announce", "tick": 6, "frame": 1,
                     "text": "Target area was blocked"},
                    {"seq": 3, "event": "unit_idle", "tick": 7, "unit": 2, "owner": 0},
                ]}

        newest, events, speech = await read_events(FakeClient(), 0, 0)
        self.assertEqual(newest, 3)
        self.assertEqual([event["event"] for event in events], ["order_done", "unit_idle"])
        self.assertEqual(speech, [{"tick": 6, "event": "announce",
                                   "text": "Target area was blocked"}])

    def test_speech_events_keeps_only_spoken_kinds(self):
        events = [{"event": "announce", "tick": 1, "frame": 0, "text": "blocked"},
                  {"event": "unit_idle", "tick": 2, "owner": 0},
                  {"event": "said", "tick": 3, "text": "chat"},
                  "junk", None]
        self.assertEqual(speech_events(events),
                         [{"tick": 1, "event": "announce", "text": "blocked"},
                          {"tick": 3, "event": "said", "text": "chat"}])


if __name__ == "__main__":
    unittest.main()
