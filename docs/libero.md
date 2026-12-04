# SIP on LIBERO and LIBERO-Plus: installation, training and evaluation

SIP post-trains FastWAM-IDM, EasyWAM and GlanceWAM on LIBERO and evaluates them on LIBERO and, zero-shot, on
LIBERO-Plus. This guide installs the environment and both benchmarks, runs SIP and evaluates a checkpoint. Every
command runs on the 4 GPUs of `SIP_GPUS` after `source env.sh`.

## 1. Install the environment and the benchmarks

```bash
bash setup/libero.sh
```

The script runs once per machine, on a CPU node with network, and a rerun changes nothing. It creates the conda
environment `$SIP_ENV` with the pinned packages, checks out LIBERO and LIBERO-Plus at the evaluated commits, downloads
LIBERO-Plus' assets and writes both benchmarks' config files. It also checks out FastWAM's release code under
`$SIP_BASELINE_CODE` and downloads its checkpoint with the Wan2.2 VAE and umt5-xxl under `$DIFFSYNTH_MODEL_BASE_PATH`.
EasyWAM and GlanceWAM come from their releases at the commits listed in the [README](../README.md#base-models).

GlanceWAM runs in its release's own environment: `SIP_ENV=<its env> source env.sh` before its commands.

## 2. Prepare

```bash
python -m sip prepare libero --model fastwam
```

The task lists and the model's text contexts, once, under `$SIP_DATA/cache`.

## 3. Run SIP

```bash
python -m sip loop --run sip_fastwam --model fastwam --round0 fastwam_round0 --rounds 12
```

Round 0 collects the released model under `$SIP_DATA/rollouts/fastwam_round0`, and runs of the same model can share
it. Round k's checkpoint is `$SIP_DATA/checkpoints/sip_fastwam/round_<k>/lora.pt`. A LIBERO round collects 128
rollouts per task. [Running SIP](running.md) describes the flags, the data directory and resuming.

## 4. Evaluate a checkpoint

```bash
python -m sip evaluate --model fastwam --name base_fastwam_paper --sets libero libero_plus --plus-budget paper
python -m sip evaluate --model fastwam --name sip_fastwam_paper/round_12 \
    --lora $SIP_DATA/checkpoints/sip_fastwam/round_12/lora.pt --sets libero libero_plus --plus-budget paper
python -m sip report table $SIP_DATA/evals/base_fastwam_paper/libero_plus \
    $SIP_DATA/evals/sip_fastwam_paper/round_12/libero_plus
```

| Set | Episodes |
|---|---|
| `libero` | 4 suites × 10 tasks × 50 initial states |
| `libero_plus` | all 10,030 variants of LIBERO-Plus, zero-shot because SIP trains on LIBERO only |

All LIBERO-Plus results reported in the paper use the `paper` budgets below, for every evaluated model. This is also
the default when `--plus-budget` is omitted. The budget is selected independently of `--model`.

| `--plus-budget` | Spatial | Object | Goal | Long (`libero_10`) | Use |
|---|---:|---:|---:|---:|---|
| `paper` (default) | 220 | 280 | 300 | 520 | Reproduce the paper's LIBERO-Plus setting |
| `extended` | 400 | 400 | 400 | 700 | Additional evaluation with longer control-step budgets |

Both settings count policy control steps, excluding the 30 initial no-op settling steps. Each action passed to
`env.step` counts as one control step, regardless of the model's action-chunk size or replanning interval. An episode
ends immediately on success; exhausting its budget without success counts as failure. Both settings use all 10,030
variants, initial state 0, environment seed 42 and the release's fixed decision noise. Selecting a budget does not
change observations, instructions, model sampling or action execution.

Users may select either setting, but must report the selected budgets and use matching budgets when comparing a base
model with its SIP counterpart. Extended-budget results are additional evaluations, not the paper's reported setting.
Use separate output names, for example:

```bash
python -m sip evaluate --model easywam --name base_easywam_extended --sets libero_plus --plus-budget extended
python -m sip evaluate --model easywam --name sip_easywam_extended/round_12 \
    --lora $SIP_DATA/checkpoints/sip_easywam/round_12/lora.pt --sets libero_plus --plus-budget extended
python -m sip report table $SIP_DATA/evals/base_easywam_extended/libero_plus \
    $SIP_DATA/evals/sip_easywam_extended/round_12/libero_plus
```

The option affects only LIBERO-Plus. Standard LIBERO evaluation and LIBERO rollout collection retain their
400/400/400/700 budgets. RoboTwin retains its native per-task limits.

Each set's `protocol.json` records the actual step limits and, for LIBERO-Plus, the selected preset. Evaluation checks
this file before resuming or skipping a completed set. A different protocol requires a new `--name`; existing results
are never relabeled. Results from the earlier release retain their original metadata and should be inspected using
the `max_steps` recorded in `episodes.jsonl`. Start a new output directory with this version rather than resuming an
earlier protocol format. `sip report` displays recorded step limits and rejects mixed budgets within a suite or
mismatched budgets in paired comparisons.
