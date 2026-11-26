# Developer 5: Experiment Analysis (Weights & Biases)

`WandbExperimentService` implements the existing `ExperimentService` contract
(`app/integrations/experiments/base.py`). No contract, router or schema changes were needed:
the `/api/v1/experiments/*` endpoints and the agent's `AgentToolkit.experiments` use it as-is.

| File | What it does |
|---|---|
| `service.py` | The provider. Runs every blocking `wandb` call in `asyncio.to_thread`, one at a time. |
| `client.py` | Wraps `wandb.Api` and maps runs/projects to contract models. Translates W&B errors. |
| `analysis.py` | Pure helpers (no network): cleaning, downsampling, stats, trends, config diff, summary. |

## Enable it

In the repo-root `.env` (never commit it):

```bash
EXPERIMENT_PROVIDER=app.modules.wandb.service:WandbExperimentService
WANDB_API_KEY=...          # https://wandb.ai/authorize
WANDB_ENTITY=your-team     # optional: default entity for GET /experiments/projects
```

Then `pip install -r requirements.txt` (or `docker compose up --build`) and check `GET /ready`:
the experiments provider should show `"name": "wandb", "is_mock": false`.

Without `WANDB_API_KEY` the provider still loads, and every call returns
`503 INTEGRATION_UNAVAILABLE` with a clear message. Leave `EXPERIMENT_PROVIDER` empty to keep
using the mock.

## Behaviour

- **list_projects**: projects of `entity` (or `WANDB_ENTITY`, or the key's default entity).
  `run_count` is `null` because counting runs would cost an extra API call per project.
- **list_runs**: newest first. `state` is filtered by W&B. `tags` means the run has *all* given
  tags (same as the mock).
- **get_run**: `config` without W&B internals (`_wandb`, legacy `{"value": ...}` unwrapped);
  `summary_metrics` keeps only scalars, with NaN/inf as `null`. `history` is fetched **one
  metric at a time**, because asking W&B for several keys together drops rows where one of them
  is missing (train and eval metrics are often logged at different steps). It is sampled to at
  most 500 points per metric. Without `metric_keys`, up to 20 numeric summary metrics are used.
  Unknown run gives `404 NOT_FOUND`, a rejected key gives `502` with a "check WANDB_API_KEY"
  message, and any other W&B failure gives `502 INTEGRATION_ERROR`. The key is never logged or
  returned.
- **compare_runs**: `config_diff` holds only differing keys. `metrics` gives
  last/min/max/mean per run, from history (or from the summary value when there is no
  history). `summary` is a few plain sentences:

  > On 'eval/reward' (higher is better) the best run is grpo-g8 (0.7497) and the weakest is
  > grpo-g16 (0.3984). Config differs in: algorithm, group_size, kl_coef, lr. Notes: grpo-g16
  > crashed; grpo-g16 'train/loss' contains NaN/inf values; grpo-g16 'train/loss' ended far from
  > its best value (best 0.2942 at step 59).

  The headline metric is chosen as reward > return > accuracy > f1 > score > loss
  (eval/val first). Metrics whose name contains loss/error/perplexity/kl/... count as
  "lower is better".

## For the agent (Dev 4)

Use the toolkit as usual (`tools.experiments.compare_runs(...)`). `comparison.summary` is
written to be pasted into the LLM prompt. For per-run reasoning, there is also:

```python
from app.modules.wandb.analysis import analyze_run

run = await tools.experiments.get_run(project, run_id)
for t in analyze_run(run):  # MetricTrend: metric, direction, trend, best, best_step, last, issues
    ...
```

`trend` is one of `improving | worsening | plateau | unknown` (judged on the last 30% of the
curve). `issues` flags NaN/inf, divergence (ended far from its best value) and very noisy curves.
These are good inputs for experiment recommendations ("lower the learning rate", ...).

## Tests

```bash
cd backend
python -m pytest -q tests/modules/test_wandb.py   # fake wandb.Api, no network, no key
```

Optional live check against a real project:

```bash
WANDB_API_KEY=... WANDB_TEST_PROJECT=entity/project python -m pytest -q tests/modules/test_wandb.py -k live
```
