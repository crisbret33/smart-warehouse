# Smart Warehouse RL Agent

A reinforcement learning project where a Deep Q-Network (DQN) agent learns to operate in a warehouse-like grid environment:
it must navigate around obstacles, pick up an item, and deliver it to a target location as efficiently as possible.

The project includes:

- A custom **grid-based warehouse environment** (with obstacles, item, target, penalties, rewards).
- A **DQN agent** implemented in PyTorch (with replay buffer and target network).
- **Curriculum learning**: training from simple to complex warehouse layouts.
- **Transfer learning** across levels: the same agent is progressively reused/inherited.
- **Domain randomization**: each episode has a different randomized layout (obstacles + item + target).
- A **training pipeline** with reward plotting.
- An **interactive web UI** (FastAPI + HTML/JS) to visualize the trained agent step-by-step.

---

## 1. Environment: WarehouseEnv

The environment is defined in:

```
warehouse_rl/envs/warehouse_env.py
```

### Core features

- Grid-based world (e.g. 5x5, 8x8, 10x10).
- Agent always starts at `(0,0)`.
- An item is placed somewhere in the grid.
- A target location is placed somewhere else.
- Several cells may contain **obstacles** that the agent cannot enter.

### State representation

Each state is a 3-dimensional vector:

```
[ agent_x , agent_y , has_item ]
```

### Action space (6 discrete actions)

```
0 = up
1 = down
2 = left
3 = right
4 = pickup
5 = drop
```

### Reward structure

- `-0.01` each time step.
- `-0.05` extra penalty when attempting to move into an obstacle or wall.
- `+1.0` reward when successfully picking up the item.
- `+5.0` reward when delivering the item to the target.

Episode termination:

- Successful delivery (`drop` while holding item on the target), or
- Timeout at 500 steps.

---

## 2. Domain Randomization

When creating the environment with `random_layout=True`, every call to `reset()` generates:

- A new set of obstacles.
- A random item position.
- A random target position.
- A constraint ensuring minimum Manhattan distance between item and target.

This forces the agent to **generalize**, not memorize a single layout.

Example:

```python
env = WarehouseEnv(
    width=10,
    height=10,
    random_layout=True,
    num_obstacles=12,
    min_manhattan_item_target=8
)
```

For the **interactive UI**, a fixed layout is used (no randomization) so behavior is easier to visualize.

---

## 3. DQN Agent

The agent is defined in:

```
warehouse_rl/agents/dqn_agent.py
```

Components:

- A small fully-connected neural network Q-function.
- A **Replay Buffer** storing transitions `(s, a, r, s', done)`.
- A **Target Network** updated periodically for stable training.
- An **ε-greedy exploration strategy**.

---

## 4. Basic Training

The script:

```
warehouse_rl/training/train_dqn.py
```

Does:

- Creates the warehouse environment (fixed layout).
- Trains the DQN agent for N episodes.
- Logs reward metrics.
- Saves model to:

```
dqn_model.pth
```

It also produces a reward graph:

```
reward_per_episode.png
```

Run with:

```bash
python -m warehouse_rl.training.train_dqn
```

---

## 5. Curriculum Learning + Transfer Learning + Domain Randomization

A more advanced training pipeline is implemented in:

```
warehouse_rl/curriculum/levels.py
warehouse_rl/training/train_curriculum.py
```

### Levels

Three progressively harder levels are defined:

1. Level 1 → 5x5 grid, no obstacles
2. Level 2 → 8x8 grid, few obstacles
3. Level 3 → 10x10 grid, many obstacles

Each level uses `random_layout=True`, so **every episode has a new layout**.

### Curriculum + Transfer

Training pipeline:

1. Train DQN on Level 1.
2. **Reuse the same agent** (transfer learning) for Level 2 and continue training.
3. Reuse again for Level 3.

This produces:

```
dqn_model_curriculum_level_1.pth
dqn_model_curriculum_level_2.pth
dqn_model_curriculum_level_3.pth
dqn_model_curriculum_final.pth
```

Run with:

```bash
python -m warehouse_rl.training.train_curriculum
```

### Per-level ε schedule

Unlike standard DQN, ε is **reset per level**:

- At the start of each level, exploration increases again.
- This prevents the agent from becoming “over-greedy” in new layouts.

---

## 6. Interactive Web UI (FastAPI)

Defined in:

```
warehouse_rl/web/app.py
```

Features:

- Grid visualization in HTML.
- Buttons:
    - **Reset**
    - **Next Step (Agent)**
- Highlights:
    - Agent (`A`)
    - Item (`I`)
    - Target (`T`)
    - Obstacles (`#`)
- Shows:
    - Step number
    - Whether the agent has the item
    - Whether delivery is done
    - Last action and reward
    - Total episode return
- Disables **Next Step** after episode ends.

Run UI:

```bash
uvicorn warehouse_rl.web.app:app --reload
```

Then open:

```
http://127.0.0.1:8000/
```

---

## 7. Project Structure

```
smart_warehouse_agent/
├── README.md
├── requirements.txt
├── warehouse_rl/
│   ├── envs/
│   │   └── warehouse_env.py
│   ├── agents/
│   │   └── dqn_agent.py
│   ├── training/
│   │   ├── train_dqn.py
│   │   └── train_curriculum.py
│   ├── curriculum/
│   │   └── levels.py
│   ├── web/
│   │   └── app.py
│   └── utils/
│       ├── replay_buffer.py
│       └── config.py
└── tests/
    ├── test_env.py
    └── test_agent.py
```

---

## 8. Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Train basic DQN:

```bash
python -m warehouse_rl.training.train_dqn
```

Train curriculum:

```bash
python -m warehouse_rl.training.train_curriculum
```

Launch UI:

```bash
uvicorn warehouse_rl.web.app:app --reload
```

---

## 9. Possible Future Extensions

- Double DQN / Dueling DQN
- PPO or SAC for more robust learning
- Multi-agent warehouse coordination
- Pygame visualization
- Heatmaps of visited states
- GIF generation of agent trajectories
- Human-vs-agent control mode

---

Enjoy experimenting with reinforcement learning and autonomous agents 🚀
