# Vedron trajectory contract audit

A small, offline proof of work for Vedron.ai's AI Associate internship. Inspired by the listing's RL-environment testing, failure-trajectory curation and evaluation-pipeline work.

Sources checked on 22 November 2026:
- https://internshala.com/internship/detail/work-from-home-part-time-artificial-intelligence-associate-internship-at-vedronai1794996163
- https://vedron.ai

This is an independent exercise. It is not affiliated with Vedron, does not use its systems or datasets, and is not an implementation of its product.

## Run

Requires Python 3.9+ and no third-party packages:

```sh
python audit.py
```

The command prints a synthetic batch report and runs 12 unit tests. The sample contains one accepted episode and one rejected episode, so its acceptance rate is 1/2. Empty batches report a null rate, not a misleading 100%.

## Local archive contract

Each episode has a nonempty `episode_id` and a nonempty list of steps. Each step contains `step_id`, `observation`, `action`, `reward`, `next_observation`, `terminated` and `truncated`. Extra keys are allowed.

Checks include:
- Zero-based, consecutive step IDs.
- Finite numeric rewards, rejecting booleans, NaN and infinity.
- Strict boolean end flags.
- No transition after termination or truncation.
- A final end flag, because this local format stores closed episodes only.
- Observation linkage between adjacent steps.
- Fixed batch denominators that retain malformed and rejected episodes.

Termination and truncation stay separate. Both may be true. Observations and actions are opaque values, checked for field presence and adjacent linkage only. The validator does not mutate its inputs.

## Limits

This is a structural archive check, not a Gymnasium adapter, environment validator, model evaluation or reward-quality score. Structurally valid trajectories can contain wrong actions, fabricated rewards or unsafe content. No task-success, privacy, PII-removal or model-performance claim is made. It does not handle streaming episodes, environment replay, JSONL ingestion or duplicate episode IDs. Inputs and examples are synthetic; no credentials or private work are included.

A useful next step would be an environment-specific replay adapter with explicit schema/version checks and independently verified reward rubrics.
