# What comes from others

| What | Where it is used | Source | Licence |
|---|---|---|---|
| Numbers of the robot: masses, lengths, rotor inertia, torque limits | `g1_tracker/g1_numbers.npz`, in this repository | `g1_29dof_with_hand.xml` of NVlabs/GR00T-WholeBodyControl, commit 1e1ec4f; the robot itself: Unitree Robotics | Apache 2.0 (`licenses/Apache-2.0.txt`), Unitree: BSD 3-Clause (`licenses/Unitree-BSD-3-Clause.txt`) |
| Gains of the joint motors | `g1_tracker/g1_numbers.npz`, in this repository | the same repository | Apache 2.0 |
| Scene and meshes | loaded by `scripts/get_data.py`, not in this repository | the same repository | as above |
| 40 motions | loaded by `scripts/get_data.py`, not in this repository | Hugging Face `lvhaidong/LAFAN1_Retargeting_Dataset`; original: Ubisoft La Forge, LAFAN1 | CC BY-NC-ND 4.0: not for commercial use, no changed copies |
| numpy, scipy, MuJoCo | installed by you | pypi | BSD 3-Clause, BSD 3-Clause, Apache 2.0 |

Changed against the source: the shapes of sole, hand and fingers are written as capsules by us; masses of the hand's links are added to the wrist.
The verdicts of SONIC in `benchmark/results.json` were measured by us with the public weights (Hugging Face `nvidia/GEAR-SONIC`, NVIDIA Open Model License); the weights are not in this repository.
