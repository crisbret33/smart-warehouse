import math
from typing import List

import numpy as np
import torch
import matplotlib.pyplot as plt

from warehouse_rl.envs.warehouse_env import WarehouseEnv
from warehouse_rl.agents.dqn_agent import DQNAgent
from warehouse_rl.utils.config import TrainingConfig


def get_epsilon(config: TrainingConfig, step: int) -> float:
    return config.epsilon_end + (config.epsilon_start - config.epsilon_end) *            math.exp(-1.0 * step / config.epsilon_decay)


def train():
    config = TrainingConfig()
    env = WarehouseEnv()
    agent = DQNAgent(
        state_dim=env.observation_space_shape[0],
        action_dim=env.action_space_n,
        config=config,
    )

    all_rewards: List[float] = []
    global_step = 0

    for episode in range(config.episodes):
        state = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            epsilon = get_epsilon(config, global_step)
            action = agent.select_action(state, epsilon)
            next_state, reward, done, _ = env.step(action)

            agent.replay_buffer.push(state, action, reward, next_state, done)
            loss = agent.update(config.batch_size, config.gamma)

            state = next_state
            episode_reward += reward
            global_step += 1

            if global_step % config.target_update_freq == 0:
                agent.update_target()

        all_rewards.append(episode_reward)
        if (episode + 1) % 10 == 0:
            avg_last = np.mean(all_rewards[-10:])
            print(f"Episode {episode+1}/{config.episodes} - Reward (last 10 avg): {avg_last:.2f}")

    torch.save(agent.q_net.state_dict(), "dqn_model.pth")
    print("Training finished.")

    # ---- Graficar recompensa por episodio ----
    episodes = np.arange(1, len(all_rewards) + 1)

    plt.figure()
    plt.plot(episodes, all_rewards, alpha=0.3, label="Reward por episodio")

    # Media móvil para ver mejor la tendencia
    window = 20
    if len(all_rewards) >= window:
        kernel = np.ones(window) / window
        moving_avg = np.convolve(all_rewards, kernel, mode="valid")
        ma_episodes = np.arange(window, len(all_rewards) + 1)
        plt.plot(ma_episodes, moving_avg, label=f"Media móvil ({window} eps)")

    plt.xlabel("Episodio")
    plt.ylabel("Reward")
    plt.title("Recompensa por episodio (training)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("reward_per_episode.png")
    plt.close()

    print("Gráfica de recompensa guardada en reward_per_episode.png")



if __name__ == "__main__":
    train()
