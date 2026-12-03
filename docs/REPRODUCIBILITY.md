# Reproducibility notes

## Protocol and provenance

The final Snake, Freeway and Overcooked feedback prompts are the verbatim
selected short-horizon checker. In the public naming scheme they are
accessed as `dynamic`. Existing slow/fast task prompts, choice criteria,
formatting, token accounting and game transitions are retained.
Earlier development experiments used more feedback settings; this
release neither includes those checkers nor renames their recorded
outcomes as results of the public method.

The intended token-budget comparison uses Snake-Hard (30 steps),
Freeway-Easy (30 steps), and Overcooked-Easy (60 steps), each with seeds
0 through 5. The wrapper exposes difficulty, seed, step allowance,
Planner generation cap and full/stream execution explicitly, so follow
the exact protocol for the result you intend to compare. It is possible
to choose different budgets, horizons or execution modes; those are
different settings, not evidence of exact historical reproduction.
A hosted model's outputs, tokenization and latency may also vary.

The fixed wall-clock request-parameter fixture was reduced to the
required static request fields, without archived states, model
responses, paths or credentials. The concrete initial state, Planner
message, Formatter input, Actor input, and checker state are generated
at run time. The fixture agrees across 7 methods, 2 skill conditions,
and 6 original seeds. Using the original observations/model text
privately for validation, all 216 applicable first-step requests were
reconstructed exactly after normalizing the model name and streaming
transport. This is an offline payload test, not a rerun of model
inference or a reproduction of its stochastic scores. The wall-clock
runner covers the final checker; any earlier runs with other checkers
remain distinct.

## Skills

Both distributed books are evaluation snapshots. Their compiled Fast
and Slow instructions and structured rules are unchanged. Historical
evidence identifiers have been anonymized and private source paths
removed; the book-file SHA-256 consequently differs from historical
run manifests. The actual instruction hashes are recorded in each
book. The older induction/refinement used a broader development
matrix; it cannot be reproduced exactly from this checkout. Do not
interpret the historical evidence IDs as accessible trajectories.

New induction/revision can run on newly collected Snake trajectories
using the three public policies. The updater expects per-policy,
per-difficulty directories with the selected format/seed cases
(including config, step and request/result records). Use the same
model profile, difficulty, seeds and formats for an aligned matrix.
Training seed indices 6–11 are distinct from test seeds 0–5.

For example, after collecting a complete matching training matrix:

```bash
python scripts/update_snake_skills.py --mode generate \
  --input-root data/runs/training/glm5_3_flash \
  --seeds 6 7 8 9 10 11 --policies persistent fresh dynamic \
  --formats raw fast_handoff fast_handoff_raw \
  --output-dir data/runs/skill-induction-preview --dry-run
```

Review the evidence pack before removing `--dry-run`. To revise a book,
use a compatible, complete skills-enabled round and a matching
baseline root with `--mode refine --input-root ... --baseline-root ...`
(see `--help`). A live induction/revision requires
`DYNAJEV_SKILL_API_KEY` and an appropriate endpoint. These utilities
do not run games. Use clear test/training splits, and do not infer a
causal effect or generalization solely from in-sample refinement.

## Outputs and reading the results

Each token-budget run writes a configuration manifest, case directories,
per-step/audit logs and an aggregate `summary.json`. A single
wall-clock run writes `manifest.json`, `steps.jsonl`, `planners.json`
and `summary.json`. The Formatter-only runner writes one case per seed.

Use the appropriate metric for the game: food and survival at the
configured horizon (Snake), crossing rate and crossing steps with
failures counted at the horizon (Freeway), and completed orders and
delivery reward (Overcooked). Keep model, skill condition, execution
mode, seed set, difficulty, budget and horizon fixed for comparisons.
The per-run summaries are descriptive, and are not substitutes for
replicated statistical evaluation.

Local batch scripts require Bash, Python in the activated environment
(or explicit `RTR_GYM_PYTHON`) and Linux `setsid`. The protected
configuration snapshots are deleted after workers stop normally; abrupt
machine failure can leave temporary files. Never commit logs,
credential-bearing runtime snapshots, or a populated `.env`.

Overcooked's native layout-specific motion-planner caches are generated
on first use and ignored by Git. The source checkout must be writable
for cache generation. They are not experimental data.

## Publication scope

No actual historical results, paper drafts, review replies, credentials,
large models or private service routes are included. In particular,
the auxiliary PvZ implementation requires separate redistribution
permission and is not part of this release. Published result tables
should be associated with their true underlying settings and provenance;
no model-service performance numbers are asserted by these code checks.
