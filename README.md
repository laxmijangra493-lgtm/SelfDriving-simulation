<img width="864" height="864" alt="image" src="https://github.com/user-attachments/assets/4d629d89-011c-4d33-a1ad-67b0aa380f97" />


# 2D Autonomous Simulation(PPO Reinforcement Learning)

A modular 2D autonomous driving simulation built from scratch using **PyTorch** and **Pygame**. An agent trained via **Proximal Policy Optimization (PPO)** learns continuous steering and throttle control in an egocentric coordinate frame to navigate a multi-lane highway and reach dynamic target checkpoints.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-RL-EE4C2C?logo=pytorch&logoColor=white)
![Pygame-CE](https://img.shields.io/badge/Pygame--CE-Visualization-green?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Demo

> *Tip: Record a short clip of `highway.py` running and replace the placeholder below with your GIF (`assets/demo.gif`) before pushing to GitHub!*

```text
[ Insert demo.gif here: ./assets/demo.gif ]
```

---

## Project Architecture

The codebase decouples physics simulation, reinforcement learning, and rendering into clean, standalone modules:

```text
├── car_env.py       # Headless 2D unicycle/bicycle kinematics, egocentric state, & reward shaping
├── train.py         # Batch-processed PPO actor-critic training loop
├── highway.py       # Pygame-CE highway renderer, sprite rotation, path trail, & live HUD
├── car.png          # Top-down sports car sprite (transparent background)
├── car_actor.pt     # Saved PyTorch actor weights (generated after running train.py)
└── README.md        # Project documentation
```

---

## How It Works

### 1. Egocentric State Space ($S \in \mathbb{R}^4$)
Instead of raw world coordinates, the policy receives observations transformed into the car's local heading frame so steering generalizes across any orientation:
* **`local_forward`**: Normalized forward distance to the target checkpoint.
* **`local_lateral`**: Normalized lateral offset (left/right) relative to the car's nose.
* **`angle_err`**: Heading error to the target wrapped within $[-1, 1]$ (normalized by $\pi$).
* **`norm_speed`**: Current forward speed normalized by `MAX_SPEED`.

### 2. Continuous Action Space ($A \in [-1, 1]^2$)
* **`steer_cmd`**: Continuous steering rate applied to the vehicle's heading angle.
* **`throttle_cmd`**: Continuous acceleration/braking command applied to vehicle speed.

### 3. Reward Shaping
To encourage smooth, human-like highway driving without stalling or erratic S-curves, each step computes:
* **Progress Reward**: Rewards reducing Euclidean distance to the active target.
* **Heading Alignment**: Rewards pointing the vehicle's nose toward the target ($\cos(\Delta\theta)$).
* **Smoothness & Anti-Stall Penalties**: Penalizes rapid steering changes (`steer_jerk`), excessive control effort, and dropping below cruising speed mid-highway.
* **Checkpoint Bonus**: `+10.0` reward upon entering the target capture radius.

---

## Quickstart

### 1. Install Dependencies
*(Note: `pygame-ce` is recommended for smooth compatibility with Python 3.12–3.14 on macOS and Linux.)*

```bash
pip install torch pygame-ce
```

### 2. Train the PPO Agent
Train the policy across randomized starting positions, headings, and speeds (saves weights to `car_actor.pt`):

```bash
python3 train.py
```

### 3. Run the Highway Simulation
Launch the Pygame visualizer using the trained policy:

```bash
python3 highway.py
```

---

## Controls

| Key | Action |
| :--- | :--- |
| **`R`** | Reset car position, clear trajectory trail, and spawn a new target |
| **`G`** | Toggle heading & target guidance overlay lines |
| **`ESC` / Close** | Exit the simulation |

---

## Future Improvements
* Making it on big scale and train it on lot more bigger data
* This was just starting..
