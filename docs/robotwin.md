# SIP on RoboTwin 2.0: installation, training and evaluation

SIP post-trains FlowWAM, OpenWAM, Long-WAM and InternW0 on RoboTwin 2.0 and evaluates them on its 50 tasks, clean and
randomized. This guide sets up RoboTwin, runs SIP and evaluates a checkpoint. Every command runs on the 4 GPUs of
`SIP_GPUS` after `source env.sh`.

## 1. Set up RoboTwin 2.0

Install the [LIBERO environment](libero.md#1-install-the-environment-and-the-benchmarks) first, since RoboTwin's builds
on it, and download `background_texture.zip`, `embodiments.zip` and `objects.zip` of RoboTwin 2.0's assets into
`$ROBOTWIN_ASSETS`.

```bash
bash setup/robotwin.sh fetch
bash setup/robotwin.sh build
bash setup/robotwin.sh internw0
```

The venv `$ROBOTWIN_ENV` builds RoboTwin as its own install scripts do, on top of the LIBERO environment and without
changing it. InternW0 runs in `$ROBOTWIN_INTERNW0_ENV`, which adds the transformers version of its release, and the
other RoboTwin models in `$ROBOTWIN_ENV`.

## 2. Prepare

```bash
$ROBOTWIN_ENV/bin/python -m sip prepare robotwin
```

The task lists, text contexts and evaluation scenes, once.

## 3. Run SIP

```bash
$ROBOTWIN_ENV/bin/python -m sip loop --run sip_flowwam --model flowwam --round0 flowwam_round0 --rounds 12
```

Likewise `--model openwam` and `--model longwam`, and `--model internw0` with `$ROBOTWIN_INTERNW0_ENV/bin/python`. A
RoboTwin round collects 100 rollouts per task. [Running SIP](running.md) describes the flags, the data directory and
resuming.

## 4. Evaluate a checkpoint

```bash
$ROBOTWIN_ENV/bin/python -m sip evaluate --model flowwam --name base_flowwam --sets robotwin
$ROBOTWIN_ENV/bin/python -m sip evaluate --model flowwam --name sip_flowwam/round_12 \
    --lora $SIP_DATA/checkpoints/sip_flowwam/round_12/lora.pt --sets robotwin
python -m sip report robotwin $SIP_DATA/evals/base_flowwam $SIP_DATA/evals/sip_flowwam/round_12
```

RoboTwin 2.0 follows the official protocol: 100 scenes per task and setting from seed 100000, with the unseen textures
and instructions. `sip report robotwin` gives the second evaluation minus the first, episode by episode, as in Table 2.
