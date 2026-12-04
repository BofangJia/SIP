# Running SIP

`python -m sip` has four commands. The [LIBERO](libero.md) and [RoboTwin 2.0](robotwin.md) guides give the commands of
the paper, and every command runs on the 4 GPUs of `SIP_GPUS`.

| Command | |
|---|---|
| `loop` | SIP's rounds: collect, pack, train ([`sip/method/loop.py`](../sip/method/loop.py)) |
| `evaluate` | a checkpoint on the fixed evaluation sets ([`sip/evaluation/evaluate.py`](../sip/evaluation/evaluate.py)) |
| `report` | success rates and paired comparisons ([`sip/evaluation/report.py`](../sip/evaluation/report.py)) |
| `prepare` | one-time preparation of task lists, text contexts and evaluation scenes ([`sip/envs/prepare.py`](../sip/envs/prepare.py)) |

## Rounds

Round k (from 0) deploys π_k on the round's training episodes with fresh decision noise, packs the rollouts and trains
π_{k+1} on that collection alone, continuing π_k's adapters. π_0 is the released model, and π_k for k > 0 is the
released model with the adapters of `checkpoints/<run>/round_<k>`. Round 0's collection is the released model's,
shared by the runs of one model and collected by the first run that reaches it. Evaluation is a separate command.

## Flags of `loop`

| Flag | |
|---|---|
| `--run` | the run's name, under `checkpoints/` |
| `--model` | the base model: `fastwam`, `easywam`, `glance`, `flowwam`, `openwam`, `longwam` or `internw0` |
| `--round0` | the released model's collection under `rollouts/`, shared by the model's runs |
| `--rounds` | the number of rounds (default: 12) |
| `--seed` | the training seed (default: 0) |
| `--port` | torchrun's master port, distinct for runs in parallel (default: 29517) |

## Flags of `evaluate`

| Flag | |
|---|---|
| `--model` | the base model |
| `--name` | the output directory under `evals/` |
| `--sets` | one or more of `libero`, `libero_plus` and `robotwin` |
| `--lora` | an adapter checkpoint (without it, the released model) |
| `--plus-budget` | LIBERO-Plus budgets: `paper` (default, 220/280/300/520) or `extended` (400/400/400/700), in Spatial/Object/Goal/Long order; excludes the 30 settling steps |

The Plus budget is independent of the model and affects only `libero_plus`. Use separate `--name` values for different
budgets, and use the same budget for Base/SIP comparisons. Each set records its actual settings in `protocol.json`.

## Reports

```text
python -m sip report <set>                        success overall, per suite or setting, per LIBERO-Plus category
python -m sip report <set_a> <set_b>              b minus a on the shared episodes, with the McNemar p per group
python -m sip report table <sets...>              the same groups for several sets, paired deltas against the first
python -m sip report robotwin <eval_a> <eval_b>   b minus a on RoboTwin 2.0, as in Table 2
```

The two evaluations of a comparison share their episodes, so a difference is paired episode by episode. Every episode
of a set runs to its end, so a success rate counts all the set's episodes. LIBERO reports show the actual `max_steps`
recorded in the result rows. Paired reports require matching step budgets; a suite containing mixed budgets is rejected.

## Data directory

```text
$SIP_DATA/
├── rollouts/<collection>/          a round's rollouts: episodes.jsonl and pack/
├── checkpoints/<run>/round_<k>/    lora.pt, the adapters of π_k
├── checkpoints/<run>/rounds.json   one summary per round: the collection's success and the training loss
├── evals/<name>/<set>/             episodes.jsonl of an evaluation
├── cache/                          text contexts, LIBERO task lists, LIBERO-Plus variants and configs
└── robotwin/manifests/             RoboTwin's evaluation and collection scenes
```

Rerunning a command resumes where it stopped and keeps everything done. A run is extended by rerunning it with more
`--rounds`.

Evaluation checks the saved protocol before resuming or skipping a completed set. Changing the budget requires a new
`--name`. Start new evaluation directories when using this version with results from the earlier protocol format;
preserve the original result files and their recorded budgets.
