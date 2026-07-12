# ACT Prior + Q-Chunk RL Notes

## 1. Goal

This directory hosts the first engineering phase of the chopsticks RL stack.

The project objective is not only to solve a single grasp, but to produce a **privileged-state sim expert** that can:

- close the loop with privileged geometry
- grasp diverse objects with chopsticks
- transport them to a target region
- release them stably
- later generate large-scale simulated data for VLA training

The key constraint is that the existing BC asset is already an **ACT chunk policy** trained on real teleoperation data. The RL path should therefore adapt to ACT, rather than discarding it and returning to single-step PPO inertia.

## 2. Why This Path

### PPO

PPO is not wrong, but it is no longer the best fit here.

- The task is long-horizon and contact-rich.
- The BC asset is already chunk-based.
- PPO is on-policy and expensive in exploration.
- PPO does not naturally exploit offline demonstration buffers or chunk-space behavior regularization.

### DAPG

DAPG contributes the right intuition: demonstrations should bias exploration strongly at the beginning and less later.

However, the current ACT policy is not a standard single-step Gaussian actor, so direct DAPG-style weight loading is structurally awkward.

### AWAC / IQL / single-step offline-to-online RL

These methods are reasonable baselines, but they compress a chunk policy back into a single-step actor-critic update pattern. That sacrifices one of ACT's core strengths: temporally coherent, smooth, multi-step proposals.

### AMP

AMP is useful as an auxiliary motion-style regularizer, but not as the main RL framework for this project. It rewards human-like motion structure, but it does not by itself solve the object-centric, repeated-open-close, closed-loop decision problem.

## 3. SOTA Decision

The mainline research target for this repository is:

```text
Support-Aware QC-FQL
+ ACT hand prior
+ residual full-control RL
+ privileged-state Isaac Lab training
```

This means:

1. ACT stays as the hand prior.
2. RL learns to use, suppress, or override that prior.
3. The control space is treated in chunk form, not only one step at a time.
4. The privileged-state expert later becomes the simulator-side data generator for VLA training.

## 4. Core Formulas

### 4.1 ACT Hand Prior

Let the current hand observation be:

```text
o_t^hand \in R^16
```

The frozen ACT policy predicts a future hand target chunk:

```text
\hat{A}_{t:t+K-1}^{hand} = \pi_{ACT}(o_t^{hand})
```

where each element is an **absolute hand joint target** in physical joint-position space.

### 4.2 Support Score

In this implementation phase, the ACT support score is approximated from the normalized hand observation energy:

```text
s_{sup}(o_t) = sqrt((1 / d) * sum_{i=1}^{d} \bar{o}_{t,i}^2)
```

where `d = 16` and `\bar{o}_t` is the z-score normalized hand observation.

Smaller scores indicate the state is closer to the BC support region.

### 4.3 Support-Aware Gate

The ACT prior weight is:

```text
g_{support}(o_t) = sigma((tau - s_{sup}(o_t)) / T)
```

with:

- `tau`: support threshold
- `T`: support temperature

Training-progress decay is:

```text
g_{decay}(n) = max(1 - n / N, g_{floor})
```

where:

- `n`: current training step
- `N`: configured decay horizon
- `g_floor`: minimum decay floor

The final gate is:

```text
w_t = clip(g_{support}(o_t) * g_{decay}(n), w_{min}, w_{max})
```

This imports the best idea from DAPG-style decaying action priors while remaining compatible with ACT.

### 4.4 Raw-Action Residual Composition

The Isaac environment currently consumes raw joint-position control actions. For the hand subspace, ACT emits **absolute** targets while the RL policy predicts **raw residual actions**.

We first map the ACT absolute hand targets into the environment raw action space:

```text
a_{prior,raw}^{hand} = (a_{prior,abs}^{hand} - q_{default}^{hand}) / s_{hand}
```

where:

- `q_default^{hand}` is the robot default hand pose
- `s_hand` is the hand action scaling used by the env

The final raw hand chunk is:

```text
a_{final,raw}^{hand} = clip(w_t * a_{prior,raw}^{hand} + \Delta a_{RL,raw}^{hand}, -c, c)
```

The full action chunk is:

```text
A_{final,raw} = [A_{RL,raw}^{arm}, A_{final,raw}^{hand}]
```

This is the key bridge between the frozen ACT prior and the trainable RL policy.

### 4.5 Chunk Critic

Instead of scoring only a single action, the chunk critic scores a whole action chunk:

```text
Q_psi(s_t, A_{t:t+K-1})
```

This is the main reason chunk RL is more appropriate than reverting to standard single-step PPO or AWAC for this project.

## 5. What Is Implemented in This Phase

### Pure Torch Core

`scripts/qc_fql/prior_stack.py`

- `ActChunkPrior`
- `SupportAwareGateConfig`
- `SupportAwareGate`
- `compose_residual_chunk_actions(...)`

These are deliberately import-light so they can be tested without the full Omniverse runtime.

### Chunk-RL Scaffold

`scripts/qc_fql/train.py`

- `ChunkActor`
- `ChunkCritic`
- `PriorGuidedChunkPolicy`
- `ChunkReplayBuffer`
- `QChunkTrainer`
- `execute_action_chunk(...)`
- `collect_chunk_transition(...)`
- `extract_raw_hand_obs_from_policy_obs(...)`
- `normalize_policy_obs(...)`
- `resolve_env_cfg_from_spec(...)`
- `build_isaac_env_from_config(...)`
- `run_training_iteration(...)`
- `run_one_chunk_training_iteration(...)`
- `load_config(...)`
- `build_system_from_config(...)`

This is still a scaffold rather than the final research trainer, but it now includes the minimum training-side moving parts needed for dry-run construction and replay-ready transition assembly.

The replay buffer stores detached tensors only. This is intentional: online chunk transitions are behavior data, not part of the live autograd graph. Detaching before insertion avoids accidental backpropagation through stale rollout graphs during later critic updates.

### Privileged-State Task Upgrade

`source/hand/hand/tasks/manager_based/chopsticks/mdp/observations.py`

- builds a privileged-state observation vector from robot proprioception and object/chopstick/goal geometry

`source/hand/hand/tasks/manager_based/chopsticks/mdp/rewards.py`

- ACT expert matching reward in raw-action hand space
- chopstick midpoint proximity reward
- object lift reward
- goal tracking reward

`source/hand/hand/tasks/manager_based/chopsticks/mdp/math_utils.py`

- midpoint, goal, distance, observation-composition, and lift-margin helpers

## 6. What Is Still Research Upgrade Work

This phase does **not** yet claim a full production QC-FQL trainer.

The following remain deliberate next steps:

1. replay buffer with online/offline mixture
2. ACT rollout seeding into the buffer
3. full temperature / entropy tuning
4. chunked TD target computation
5. behavior regularization in chunk space
6. Isaac Lab launch loop for large-scale chunk rollouts
7. optional AMP auxiliary reward if motion-style stabilization is still needed

That is intentional. The current phase is building the correct interfaces first, rather than pretending the entire research stack is already complete.

## 7. Observation Design Rationale

The previous policy observation was too weak for the actual manipulation objective.

A stable chopsticks expert needs more than hand pose:

- robot joint positions
- robot joint velocities
- object position
- chopstick midpoint
- object-to-midpoint vector
- object-to-goal vector

Without these privileged signals, RL cannot reliably learn repeated correction, regrasping, transport, and release.

## 8. Why This Is Better For The Project

This path preserves your real-world data asset instead of discarding it.

- ACT is reused as a motion prior.
- RL is given room to surpass ACT where ACT is weak.
- The environment is upgraded toward a real privileged-state expert.
- The learned policy becomes a better simulator-side data generator for downstream VLA training.

That matches the overall project pipeline:

```text
Real demos -> ACT seed prior -> privileged-state chunk RL -> large simulated rollout dataset -> VLA training
```

## 9. Current Engineering Status

At the moment, the repository contains:

- tested support-aware prior utilities
- tested chunk actor/critic scaffold
- upgraded privileged-state observation and reward plumbing
- a first chunk-RL config at `source/hand/config/learning/qchunk_chopsticks.yaml`

This is the correct first engineering checkpoint before implementing the full QC-FQL training loop.

## 10. Current Runtime Blocker

The present blocker is not in the chunk-RL Python logic.

Current evidence from Isaac-side smoke tests shows:

- the QC-FQL scaffold builds successfully in `--dry-run`
- `chopsticks-v0` can be created and reset
- but repeated physics stepping crashes even after stripping the problem down to a robot-only scene

The crash persists under the following reduced conditions:

- no chopsticks
- no target object
- no reward logic
- no observation logic
- no rollout autograd graph
- high base height
- gravity disabled
- manually stepped simulation

This localizes the current runtime blocker to the `vlaarm` asset / URDF-USD articulation itself, not the ACT prior integration or the QC-FQL scaffold.

One confirmed URDF defect was found during this process:

- `joint8` was originally declared as a revolute joint without an `axis` or `limit`

Two additional static asset issues were also confirmed:

- the original `vlaarm.urdf` referenced mesh files as `./meshes/...` even though the real mesh directory is `source/hand/assets/meshes/`, which means the correct relative path from the URDF directory is not `./meshes/...`
- the URDF referenced a non-ASCII mesh filename `手掌.obj`, which is undesirable for Isaac Sim conversion and downstream asset tooling

The repository now contains `scripts/urdftrans/urdf_sanitizer.py`, which repairs these issues by:

- fixing malformed joints such as `joint8`
- rewriting mesh references to correct relative paths for the sanitized URDF output location
- creating ASCII mesh aliases for non-ASCII filenames

The repository now treats `joint8` as fixed in the URDF-side diagnostic path and the RL scaffold has been aligned to a 6-DoF arm plus 16-DoF hand assumption for future stable assets.
