# Counterfactual Replay

**Step-level credit assignment for LLM agents via suffix replay.**

When an agent fails a multi-step task, which step actually caused the failure? This harness answers
that by counterfactual intervention. It takes a failed trajectory, restores the environment to step
`k` exactly as it was, swaps in a corrected action at `k`, lets the agent and user simulator play out
the rest of the episode, and records whether the outcome flips to success. Doing this for every step
of every failed run gives step-level credit, and aggregating by step type shows *where* agents fail.

Primary benchmark: [τ-bench](https://github.com/sierra-research/tau-bench) (retail + airline). The
core does not depend on any benchmark, so a new one only needs an adapter.

---

## How a replay works

```
recorded failed trajectory:   s0 ─a0─▶ s1 ─a1─▶ ... ─a(k-1)─▶ sk ─ak─▶ ... ─▶ FAIL
                              └──────── forced prefix ────────┘  │
                                (actions + user turns from log,  │ inject a'k  (corrected)
                                 env re-executed & fingerprint-  │   or ak     (identity → fidelity)
                                 checked against the record)     ▼
                                                    fresh suffix: agent + user sim ─▶ evaluate() ─▶ outcome
```

- **Credit** for step k is `P(success | a'k) − P(success | ak)`. The second term comes from identity
  replays, so credit is measured against replay noise instead of against 0.
- **Fidelity** is the rate at which identity replays (original action, freshly sampled suffix) reproduce
  the original outcome. If fidelity is low, credit numbers mean nothing. Check it before running the
  main sweep.
- **Corrected actions** come from an oracle aligned to τ-bench's ground-truth action list (upper
  bound), or from an LLM critic (realistic setting). Random perturbations serve as a control.

---

## Repository layout

```
counterfactual-replay/
├── README.md
├── pyproject.toml                  # package `cfreplay`; extras: [tau] [torch] [analysis] [dev]
├── .env.example                    # API keys (copy to .env, never commit)
├── .gitignore
│
├── configs/                        # every reported number = script + one of these configs
│   ├── default.yaml                # seed, paths, budget, concurrency
│   ├── env/                        # tau_retail, tau_airline, toy
│   ├── agent/                      # api_tool_calling (hosted), hf_local (PyTorch)
│   ├── intervention/               # oracle, llm_critic, identity
│   └── experiment/                 # collect_baseline, fidelity, credit_sweep, train_credit_model
│
├── src/cfreplay/
│   ├── cli.py                      # `cfreplay collect|filter|fidelity|replay|classify|analyze|train`
│   ├── core/                       # BENCHMARK-AGNOSTIC: never imports a benchmark
│   │   ├── trajectory.py           #   Step / Trajectory + serialization
│   │   ├── actions.py              #   ToolCall / AgentMessage / UserMessage, canonical equality
│   │   ├── environment.py          #   ReplayableEnv protocol (reset/step/fingerprint/evaluate)
│   │   ├── agent.py                #   Agent protocol
│   │   ├── user.py                 #   UserSimulator protocol
│   │   ├── replay.py               #   ★ SuffixReplayer: forced prefix → inject → rollout → evaluate
│   │   ├── determinism.py          #   seeding, temperature, forced-prefix mechanics
│   │   ├── outcome.py              #   ReplayResult, success predicates
│   │   └── errors.py               #   PrefixDivergenceError, budget errors, ...
│   ├── adapters/
│   │   ├── registry.py             #   "tau_retail" → adapter factory
│   │   ├── tau_bench/              #   ★ primary benchmark
│   │   │   ├── env_adapter.py      #     DB deepcopy snapshot/restore, DB-hash fingerprint
│   │   │   ├── user_sim.py         #     recorded prefix turns + cached live suffix turns
│   │   │   ├── trajectory_io.py    #     tau-bench result JSON ↔ Trajectory
│   │   │   ├── oracle.py           #     align step k with ground-truth actions
│   │   │   └── tools_schema.py     #     validate corrected tool args
│   │   └── toy/                    #   offline deterministic benchmark; proves agnosticism, powers tests
│   ├── agents/
│   │   ├── tool_calling_api.py     #   hosted model via litellm
│   │   ├── hf_local.py             #   open-weight model via PyTorch + transformers
│   │   ├── forced.py               #   replays recorded actions for steps < k
│   │   └── prompts.py
│   ├── llm/
│   │   ├── client.py               #   retries, backoff, accounting
│   │   ├── cache.py                #   ★ sqlite content-addressed cache → reproducible + cheap re-runs
│   │   └── cost.py                 #   budget enforcement
│   ├── interventions/              # how a'k is produced
│   │   ├── base.py  oracle.py  llm_critic.py  identity.py  perturb.py  validate.py
│   ├── credit/
│   │   ├── attribution.py          #   credit(k) with noise baseline
│   │   ├── search.py               #   exhaustive / earliest-flip / binary search over k
│   │   ├── blame.py                #   decisive step(s) per failed run
│   │   └── aggregate.py            #   failure share by step type / domain / model
│   ├── taxonomy/
│   │   ├── step_types.py           #   TOOL_SELECTION, TOOL_ARG_CONSTRUCTION, POLICY_CHECK, ...
│   │   ├── rule_classifier.py  llm_classifier.py
│   │   └── agreement.py            #   kappa vs a hand-labelled sample
│   ├── fidelity/
│   │   ├── agreement.py            #   identity-replay outcome agreement + bootstrap CI
│   │   └── divergence.py           #   where/why replayed suffixes diverge
│   ├── learned/                    # optional PyTorch extension: predict decisive step w/o replays
│   │   ├── dataset.py  model.py  train.py  evaluate.py
│   ├── runner/
│   │   ├── jobs.py                 #   hashed ReplayJob → idempotent, resumable sweeps
│   │   ├── executor.py             #   concurrency, retries, rate limits, budget stop
│   │   └── store.py                #   sqlite results + jsonl export
│   ├── analysis/
│   │   ├── stats.py  tables.py  plots.py
│   └── utils/
│       ├── config.py  hashing.py  io.py  logging.py
│
├── scripts/                        # the experiment pipeline, run in order
│   ├── 01_collect_baseline.py      #   agent × tau-bench × N trials → data/raw
│   ├── 02_filter_failures.py       #   failed runs minus infra failures → data/failures
│   ├── 03_fidelity_check.py        #   identity replays → fidelity number (GATE)
│   ├── 04_run_replays.py           #   main sweep: every failed run × every agent step k
│   ├── 05_classify_steps.py        #   StepType for every step
│   ├── 06_analyze.py               #   credit, decisive steps, tables, figures
│   └── 07_train_credit_model.py    #   optional learned model
│
├── examples/
│   ├── replay_one_run.py           # smallest end-to-end demo
│   └── custom_env.py               # how to add a new benchmark
│
├── tests/                          # all offline: toy env + stub LLM
│   ├── conftest.py  fixtures/
│   ├── test_trajectory.py  test_replay_prefix.py  test_replay_identity.py
│   ├── test_interventions.py  test_attribution.py  test_runner_resume.py
│   └── test_tau_adapter.py         # skipped unless tau_bench is installed
│
├── notebooks/                      # exploration only, never the source of a reported number
├── docs/
│   ├── design.md  methodology.md  taxonomy.md  results.md
├── data/        (gitignored)       # raw/ failures/ replays/ labels/ cache/
└── results/                        # tables/ (committed) figures/
```

★ = the parts that carry the project.

---

## Build order

| # | Milestone | Done when |
|---|---|---|
| M0 | `core/` types + `adapters/toy` + tests | `pytest` passes offline |
| M1 | `SuffixReplayer` on toy env | identity replay with a deterministic agent reproduces 100% of outcomes |
| M2 | τ-bench adapter + `llm/cache` + baseline collection on a **small** slice (~20 retail tasks) | trajectories round-trip; forced prefix never raises `PrefixDivergenceError` |
| M3 | Fidelity check on the small slice | agreement is high; divergences are understood (`fidelity/divergence.py`) |
| M4 | Oracle intervention + full exhaustive sweep, both domains | results store complete; the sweep can resume after a crash |
| M5 | Taxonomy + classifier agreement + analysis | `results/tables/*` and figures generated by `06_analyze.py` |
| M6 | LLM-critic intervention, packaging, `examples/custom_env.py`, docs | `pip install .` works; toy + τ-bench both run from one CLI |
| M7 | *(optional)* learned credit model in PyTorch | beats "last step" and LLM-judge baselines on held-out tasks |

Start small. Get M1–M3 working on a slice before spending money on the full sweep. The cache keeps
re-runs from costing anything extra.

---

## Research questions and success criteria

The experiments are built to answer three questions. Each result is produced by one script and
config, and the Result column is filled in only from `results/tables/`.

| # | Question | Success criterion / hypothesis | Produced by | Result |
|---|---|---|---|---|
| RQ0 | Can a failed trajectory be replayed faithfully from any step? | Identity replays (original action, fresh suffix) agree with the original outcome **≥ 95%** of the time | `scripts/03` → `results/tables/fidelity.csv` | |
| RQ1 | At what scale can step-level credit be assigned? | Exhaustive sweep over every agent step of **~600 failed τ-bench runs** (on the order of 8–9k replays) | `scripts/01`, `02`, `04` → `results/tables/sweep_summary.csv` | |
| RQ2 | Where do agents fail? | *H1:* a few step types (≈3) account for most decisive failures. *H2:* tool-argument construction is the single largest category | `scripts/05`, `06` → `results/tables/failure_share_by_step_type.csv` | |
| — | Is the harness benchmark-agnostic? | The same CLI runs τ-bench and the toy benchmark, and a new benchmark needs only an adapter | `adapters/toy`, `examples/custom_env.py` | |

Sizing the sweep: a τ-bench trajectory has roughly 10–20 agent steps, so ~600 failed runs × ~14
steps each comes to about 8–9k replays. That's why `credit/search.py` defaults to exhaustive search;
the cheaper search strategies are measured against it.

---

## Setup (once code exists)

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e ".[tau,analysis,dev]"      # add ,torch for hf_local / learned model
copy .env.example .env                    # then fill in keys
pytest
```

---

## License

[MIT](LICENSE)
