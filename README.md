# Ten Controllers, One Broken Elbow

> **Status:** 🚧 Work in progress. All code is written and its tests pass.
>
> **Tuning is still missing.** Every controller runs on rough starting gains, so there are no results or rankings yet. Until tuning is done, any number this project prints says nothing about which controller is better.

**Goal:** Compare ten controllers on the same job: draw a clean figure 8, then save the arm when its elbow suddenly dies.

## Problem

Robots that share a workspace can hurt each other when one of them fails. If an elbow dies in the middle of a move, the forearm drops onto whatever is below. The motors that still work have about a second to pull it clear.

## Planned approach

Ten identical arms stand in a regular decagon in Gazebo. Each arm has two links and four joints: a base that turns, a shoulder, and a ball-and-socket elbow. Each arm belongs to one controller. Only the chosen arm moves.

1. **Draw.** The arm draws an upright figure 8 in the shared middle (fully actuated).
2. **Snap.** Both elbow motors die. The next arm's hand waits right below.
3. **Rescue.** Only the base and the shoulder can pull the dead forearm away (underactuated).

**Controllers:** SMC, PID, LQR, MPC, RL, computed torque, adaptive, H-infinity, backstepping, neural network SMC.

## What we compare

### 1. Retracing the link (the big one)

When the elbow dies, the forearm is lying on one exact line in space. Because it is there, **nothing else can be there**. That line is the only space we know is empty. So the safest way out is straight back along it, like pulling a sword back into its sheath.

**Measured:** how far the end of link 2 strays from that exact 3D line, in cm. 0 is perfect. It counts from the snap until the end has slid back the full length of the link. After that the arm is safe, so nothing counts.

**Why 100 N m:** it is the most realistic motor limit for this arm's mass and link lengths. Holding the arm straight out takes 31 N m, or 45 N m with the hidden load. Drawing the figure 8 with that load peaks at 49 to 56 N m, so 100 leaves about double.

Every controller gets two scores:

1. **Realistic score.** Tuned with every motor limited to 100 N m: the stray at all three snap points, with the average, best and worst.
2. **Torque score.** The same tuned version with the limit removed: the closest average, the torque it needs, and whether it gets under 0.5 cm. The torque goes up step by step. When three steps in a row give the same result, more torque won't help, and the lowest one counts.

**To compare:** the lower realistic average is better. Then come the three points, then the torque score.

```bash
python3 -m evaluation.retrace --torque
```

### 2. The other rescue scores

| Score | Question | Better |
|---|---|---|
| Crash | Did the dead link hit the next arm? Yes or no | No |
| Closest pass | How much space was left between the two arms? (cm) | Higher |
| Safe after | How long until the hand stays inside the safe circle, 1 m around its own shoulder? (s) | Lower |
| Sway at the end | How fast does the dead link still swing in the last 5 s? (rad/s) | Lower |

### 3. The drawing scores

| Score | Question | Better |
|---|---|---|
| Figure 8 error | How far is the hand from where it should be? (mm, root mean square) | Lower |
| Hidden weight | The same, with extra weight at the hand that the controller is not told about (mm) | Lower |
| Effort | How much torque did it use over time? (N²m²s) | Lower |
| Shaking | How much does the torque jump around? (N m per second) | Lower |
| Slowest compute | How long does one decision take at worst? (µs) | Lower |

### What keeps it fair

- Same arm, same figure 8, same torque limit, same gate for everyone.
- The elbow dies at the same three spots for everyone: edge, crossing and centre.
- Retracing is compared on the **average** of the three rescues, with the best and worst beside it. The other rescue scores show the **worst**, because one bad rescue is one broken arm.

## Roadmap

- [x] Step 1: Container
- [x] Step 2: Arm model (URDF)
- [x] Step 3: Arena: ten arms, figure 8, torque gate, elbow switch
- [x] Step 4: All ten controllers, not tuned
- [x] Step 5: Logging, scoreboard and tuning tools
- [ ] Step 6: Tune SMC, first demo video
- [ ] Step 7: Tune PID, LQR, MPC and RL
- [ ] Step 8: First comparison, five controllers
- [ ] Step 9: Tune the other five
- [ ] Step 10: Final comparison, all ten
- [ ] Step 11: MATLAB and Simulink versions of the rescue

## Where things are

| Folder | What is inside |
|---|---|
| `params.yaml` | Every number. Gains are under `tunable`, the rest under `fixed` |
| `controllers/<name>/` | Everything about one controller: code, tests, later its MATLAB files |
| `controllers/shared/` | What all controllers use: the arm's equations, the rescue path, the ROS 2 nodes |
| `arena/` | Arm model, Gazebo world, figure 8, gate, referee, quick simulator |
| `evaluation/` | Scores, scoreboard, tuning bench |

## Tech stack

Ubuntu 24.04 (Docker) · ROS 2 Jazzy · Gazebo Harmonic · Pinocchio · CasADi · Stable-Baselines3 · C++17 · Python 3.12

## How to run

Inside the container, from the project folder:

```bash
# build, then open a new terminal so it finds the build
colcon build

# run all tests
colcon test && colcon test-result --verbose
pytest

# one run in Gazebo
ros2 launch broken_elbow demo.launch.py controller:=smc scenario:=elbow_failure snap:=centre

# the same run without Gazebo, in about a second
python3 -m arena.quick_sim --controller smc --scenario elbow_failure --snap centre

# try new gains: old and new scores side by side, plus a plot. params.yaml stays as it is
python3 -m evaluation.tune --controller smc --set rescue_calm=20

# fly every controller and write the scoreboard
python3 -m evaluation.scoreboard --fly

# train RL (takes long; try --steps 20000 first)
python3 -m controllers.rl.train_rl
```
