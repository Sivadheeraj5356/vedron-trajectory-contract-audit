"""Synthetic RL episode contract audit for the Vedron.ai internship.

Run: python audit.py
Offline standard-library exercise, not a Gymnasium adapter or reward-quality metric.
The local archive format requires closed episodes. It permits extension keys and
opaque JSON observations/actions. It does not validate environment semantics.
"""
import copy
import json
import math
import unittest

REQUIRED = {"step_id", "observation", "action", "reward", "next_observation",
            "terminated", "truncated"}


def audit(episode):
    """Return deterministic structural errors without modifying the episode."""
    if not isinstance(episode, dict):
        return ["episode:not_object"]
    errors = []
    if not isinstance(episode.get("episode_id"), str) or not episode["episode_id"].strip():
        errors.append("episode_id:missing_or_empty")
    steps = episode.get("steps")
    if not isinstance(steps, list) or not steps:
        return errors + ["steps:missing_or_empty"]
    for index, step in enumerate(steps):
        prefix = f"step[{index}]"
        if not isinstance(step, dict):
            errors.append(f"{prefix}:not_object")
            continue
        missing = REQUIRED - step.keys()
        for field in sorted(missing):
            errors.append(f"{prefix}.{field}:missing")
        if type(step.get("step_id")) is not int or step.get("step_id") != index:
            errors.append(f"{prefix}.step_id:expected_{index}")
        reward = step.get("reward")
        if type(reward) not in (int, float) or (type(reward) is float and not math.isfinite(reward)):
            errors.append(f"{prefix}.reward:not_finite_number")
        flags_valid = True
        for flag in ("terminated", "truncated"):
            if type(step.get(flag)) is not bool:
                errors.append(f"{prefix}.{flag}:not_boolean")
                flags_valid = False
        if flags_valid:
            closed = step["terminated"] or step["truncated"]
            if closed and index < len(steps) - 1:
                errors.append(f"{prefix}:transition_after_episode_end")
            if not closed and index == len(steps) - 1:
                errors.append(f"{prefix}:unclosed_episode")
        if index and isinstance(steps[index - 1], dict):
            previous = steps[index - 1]
            if "next_observation" in previous and "observation" in step:
                if previous["next_observation"] != step["observation"]:
                    errors.append(f"{prefix}.observation:broken_link")
    return errors


def summarize(episodes):
    """Use all supplied episodes as denominator, including rejected records."""
    results = [{"index": i, "errors": audit(ep)} for i, ep in enumerate(episodes)]
    accepted = sum(not record["errors"] for record in results)
    return {"total": len(results), "accepted": accepted,
            "rejected": len(results) - accepted,
            "acceptance_rate": accepted / len(results) if results else None,
            "records": results}


def fixture():
    return {"episode_id": "synthetic-001", "steps": [
        {"step_id": 0, "observation": {"state": "start"}, "action": "inspect",
         "reward": 0.0, "next_observation": {"state": "review"},
         "terminated": False, "truncated": False},
        {"step_id": 1, "observation": {"state": "review"}, "action": "finish",
         "reward": 1.0, "next_observation": {"state": "done"},
         "terminated": True, "truncated": False}]}


class ContractTests(unittest.TestCase):
    def test_accept_closed_episode(self):
        self.assertEqual(audit(fixture()), [])

    def test_accept_time_limit_truncation(self):
        ep = fixture()
        ep["steps"][-1].update(terminated=False, truncated=True)
        self.assertEqual(audit(ep), [])

    def test_reject_broken_observation_chain(self):
        ep = fixture()
        ep["steps"][1]["observation"] = {"state": "wrong"}
        self.assertIn("step[1].observation:broken_link", audit(ep))

    def test_reject_transition_after_end(self):
        ep = fixture()
        ep["steps"][0]["terminated"] = True
        self.assertIn("step[0]:transition_after_episode_end", audit(ep))

    def test_reject_unclosed_archive(self):
        ep = fixture()
        ep["steps"][-1]["terminated"] = False
        self.assertIn("step[1]:unclosed_episode", audit(ep))

    def test_reject_nan_and_infinity(self):
        for reward in (float("nan"), float("inf"), float("-inf")):
            ep = fixture()
            ep["steps"][0]["reward"] = reward
            self.assertIn("step[0].reward:not_finite_number", audit(ep))

    def test_reject_boolean_reward(self):
        ep = fixture()
        ep["steps"][0]["reward"] = True
        self.assertIn("step[0].reward:not_finite_number", audit(ep))

    def test_reject_integer_end_flag(self):
        ep = fixture()
        ep["steps"][0]["terminated"] = 0
        self.assertIn("step[0].terminated:not_boolean", audit(ep))

    def test_report_missing_fields(self):
        ep = fixture()
        del ep["steps"][0]["action"]
        self.assertIn("step[0].action:missing", audit(ep))

    def test_reject_non_object_and_empty(self):
        self.assertEqual(audit(None), ["episode:not_object"])
        self.assertIn("steps:missing_or_empty", audit({"episode_id": "x", "steps": []}))
        ep = fixture()
        ep["steps"][0] = None
        self.assertIn("step[0]:not_object", audit(ep))

    def test_reject_bad_step_sequence(self):
        ep = fixture()
        ep["steps"][1]["step_id"] = 3
        self.assertIn("step[1].step_id:expected_1", audit(ep))

    def test_fixed_denominator_and_purity(self):
        ep = fixture()
        snapshot = copy.deepcopy(ep)
        report = summarize([ep, None, {}])
        self.assertEqual((report["total"], report["accepted"], report["rejected"]), (3, 1, 2))
        self.assertEqual(report["acceptance_rate"], 1 / 3)
        self.assertEqual(ep, snapshot)
        self.assertIsNone(summarize([])["acceptance_rate"])


if __name__ == "__main__":
    print(json.dumps(summarize([fixture(), {"episode_id": "synthetic-empty", "steps": []}]), indent=2))
    unittest.main(verbosity=2)
