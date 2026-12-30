# Code General Tracking

**A motion tracker for the Unitree G1 humanoid in plain code.** No neural network, no training, no physics library inside the controller. It reads the joints, the IMU and its own last command, and follows a human motion. One set of weights for all motions.

The code was written by an AI agent (Claude). [中文说明](README_zh.md)

> Simulation only. Never tried on a real robot; do not put it on one as it is.

## Install

Python 3.10 or newer, and `gcc` (the C file is compiled at the first run).

```bash
git clone git@github.com:wangjingbo1219/Code-General-Tracking.git
cd Code-General-Tracking
pip install -e ".[sim,test]"
```

## Use

```bash
python scripts/example.py                                # three squats; no MuJoCo, no download
python scripts/get_data.py                               # scene and motions into data/ (about 120 MB)
python scripts/run_mujoco.py walk2_subject1 --start 103  # follow one motion; --view opens a window, --save run.npz keeps the poses
python scripts/evaluate.py --jobs 8                      # the exam: 194 clips
python -m pytest                                         # quick checks
```

In your own loop, every 20 ms:

```python
from g1_tracker import Tracker

tracker = Tracker()
tracker.reset()
target = tracker.act(dict(
    q=..., dq=..., quat=..., gyro=..., last_action=...,          # 29 joints, IMU (w x y z; turning rate in the pelvis frame), last command
    ref_q=..., ref_dq=..., ref_quat=..., ref_pos=...,            # the motion: 46 rows, now and the next 0.9 s
))                                                               # 29 joint targets for the PD motors
```

Place and speed of the pelvis are not given; the tracker estimates them.

## How it works

1. **Preview.** The body is linearised around the next 0.86 s of the motion. A Riccati sweep gives what an error costs from there on.
2. **Look-ahead.** In every step the next 0.4 s are simulated with our own physics and its exact derivative, and the plan is improved once (iLQR).
3. **Estimator.** Speed and height of the trunk from the balance of momentum and the feet at rest. It also learns a delay of one step, dry friction, masses, and what the acceleration is wrong by.

## Results

The MuJoCo scene of the public [SONIC release](https://github.com/NVlabs/GR00T-WholeBodyControl) (G1 with hands, 36.2 kg), clips of 10 s from LAFAN1, 194 hidden clips of takes that were not used for tuning. Lost = pelvis, a hand or a foot 25 cm off in height, or the pelvis turned 57 degrees away. No noise, no pushes.

| Clips kept | this code, three runs | SONIC, public weights, one run |
|---|---|---|
| all, 194 | 169, 163, 162 | 159 |
| without falling and getting up, 164 | 152, 149, 148 | 153 |
| walk, 30 | 29, 29, 29 | 30 |
| run, 30 | 29, 29, 29 | 30 |
| sprint, 15 | 14, 12, 12 | 14 |
| dance, 30 | 29, 29, 29 | 29 |
| jumps, 14 | 9, 10, 7 | 12 |
| fight, 30 | 28, 26, 28 | 26 |
| fight and sports, 15 | 14, 14, 14 | 12 |
| fall and get up, 30 | 17, 14, 14 | 6 |

The runs differ by a change of one weight by 1/1000 or by a new exam program: single clips are chaotic, so compare several runs. Clip by clip: `benchmark/results.json`. A step takes 5 to 7 ms on one core.

## Limits

- Perfect sensors, no real robot.
- The first step assumes that the robot starts in the pose and at the speed of the motion.
- The contact law was chosen by its closeness to MuJoCo, and the exam runs in MuJoCo.
- One data set. We do not know whether SONIC was trained on it.
- The masses and lengths of the robot must be right: `g1_tracker/g1_numbers.npz` is the G1 with hands.

## Files

```
g1_tracker/    the controller: tracker.py, estimator.py, g1body.c + g1body.py (own physics), g1_numbers.npz (the robot)
scripts/       example.py, get_data.py, run_mujoco.py, evaluate.py
benchmark/     the clips and the results, clip by clip
tests/         quick checks
```

## Licence

Not chosen yet; until then all rights are reserved. What comes from others, and its licences: [THIRD_PARTY.md](THIRD_PARTY.md). LAFAN1 is CC BY-NC-ND 4.0 and is not in this repository.
