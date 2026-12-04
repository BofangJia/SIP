# Method and code map

SIP post-trains an IDM-based world action model (WAM) by updating only its world model. Each round has three steps: (1)
**closed-loop rollouts** of the current policy with fresh decision noise, one per independent initial context, each
with one binary success label, (2) **success-conditioned supervision**, which keeps the futures the world model imagined
in the successful rollouts as training targets, and (3) **self-imagination flow matching**, which fits the world model
to them with its own flow-matching objective. The representation the action expert reads and the action expert itself
stay frozen, so the policy changes only through what the world model imagines.

## Code map

| Paper | Code |
|---|---|
| Imagination-conditioned policy (Eq. 1–3): generation, frozen readout Φ0, action expert | `sip/models/<benchmark>/<model>.py` (`serve`), [`sip/method/lora.py`](../sip/method/lora.py) |
| On-policy rollouts with fresh decision noise (Eq. 5–6), one per independent initial context | `training_jobs` in [`sip/envs/libero.py`](../sip/envs/libero.py) and [`sip/envs/robotwin.py`](../sip/envs/robotwin.py), [`sip/envs/rollout.py`](../sip/envs/rollout.py) |
| Success-conditioned supervision measure, 1 / (G+ K T) per decision (Eq. 9) | [`sip/method/data.py`](../sip/method/data.py) (`decision_probabilities`, `DecisionDataset`) |
| Self-imagination flow matching L_W (Eq. 10–11) | each model's `world_loss`, [`sip/method/train.py`](../sip/method/train.py) |
| Rounds k → k+1 | [`sip/method/loop.py`](../sip/method/loop.py) |
| Evaluation with the releases' fixed decision noise, paired comparisons | [`sip/evaluation/evaluate.py`](../sip/evaluation/evaluate.py), [`sip/evaluation/report.py`](../sip/evaluation/report.py) |

## Hyperparameters

The hyperparameters of the supplementary material are constants in the code. LoRA has rank 32 and alpha 32, so its
update is scaled by alpha / rank = 1, on the q/k/v/o projections of self- and cross-attention and on both FFN linears
of every world-model block ([`sip/method/lora.py`](../sip/method/lora.py)). Training uses AdamW (0.9, 0.999), weight
decay 0, learning rate 1e-4, 100 warm-up steps, cosine decay to 0, 1,200 steps of 64 samples and gradient-norm clipping
1.0 ([`sip/method/train.py`](../sip/method/train.py)). A round continues the previous adapters with a fresh optimizer
and schedule. A LIBERO round collects 128 rollouts per task, a RoboTwin round 100 per task.

## Repository layout

```text
setup/                 env.example.sh, libero.sh, robotwin.sh, requirements.txt
sip/
├── __main__.py        python -m sip loop | evaluate | report | prepare
├── paths.py           where data, weights and release code live
├── method/            SIP itself
│   ├── lora.py        the world model's adapters, the frozen readout
│   ├── data.py        a round's rollouts packed for training, the supervision measure
│   ├── train.py       one round's update (L_W)
│   └── loop.py        the rounds: collect, pack, train
├── evaluation/
│   ├── evaluate.py    the fixed evaluation sets
│   └── report.py      success rates, paired McNemar comparisons, Table 2's RoboTwin endpoint
├── envs/
│   ├── libero.py      LIBERO and LIBERO-Plus: observation, episode, every collection's and evaluation's episodes
│   ├── robotwin.py    RoboTwin 2.0: environment boundary, episode, scene manifests and episodes
│   ├── rollout.py     batching GPU servers and env workers
│   └── prepare.py     one-time preparation: task lists, text contexts, evaluation scenes
└── models/            the released models (the interface in __init__.py), codec.py, text.py
    ├── libero/        fastwam.py, easywam.py, glance.py
    └── robotwin/      flowwam.py, openwam.py, longwam.py, internw0.py
```

## Base models in the code

Each module in `sip/models/` states in its docstring how it reproduces its release's deployment, with file and line
references into the release code, and the few places where it computes the same function differently. The EasyWAM,
FlowWAM, OpenWAM and Long-WAM modules also read the Wan2.2 VAE and umt5-xxl under `$DIFFSYNTH_MODEL_BASE_PATH` that
`setup/libero.sh` downloads.
