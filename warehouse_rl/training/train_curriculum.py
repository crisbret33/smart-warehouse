import math
import copy
from typing import List, Tuple

import numpy as np
import torch

from warehouse_rl.agents.dqn_agent import DQNAgent
from warehouse_rl.utils.config import TrainingConfig
from warehouse_rl.curriculum.levels import get_curriculum_envs

def get_epsilon(config: TrainingConfig, step: int) -> float:
    """Estrategia epsilon-greedy con decaimiento exponencial."""
    return config.epsilon_end + (config.epsilon_start - config.epsilon_end) * math.exp(
        -1.0 * step / config.epsilon_decay
    )


def train_curriculum():
    """
    Entrena un único DQNAgent a través de varios niveles de dificultad creciente.
    - Usa curriculum learning + transfer learning.
    - Dentro de cada nivel, guarda el MEJOR modelo según success_rate (ventana 50 episodios),
      y al final del nivel restaura ese mejor estado antes de pasar al siguiente.
    """

    config = TrainingConfig()

    # Definición de los niveles del curriculum
    levels: List[Tuple[str, object]] = get_curriculum_envs()

    # Número de episodios por nivel (debe tener la misma longitud que 'levels')
    # Puedes ajustar estos valores si quieres que el agente entrene más/menos en cada fase.
    episodes_schedule = [
        300,   # Level 0: 5x5, estático, sin obstáculos
        500,   # Level 1: 5x5, estático, con obstáculos
        1000,  # Level 2: 5x5, item random, target fijo
        1500,   # Level 3: 5x5, item+target random, obstáculos fijos
        2000,   # Level 4: 6x6, random layout
        2500,   # Level 5: 8x8, random layout
        3000,  # Level 6: 10x10, random layout
    ]

    assert len(episodes_schedule) == len(
        levels
    ), "episodes_schedule debe tener el mismo tamaño que get_curriculum_envs()"

    # Creamos el agente a partir del primer entorno
    _, first_env = levels[0]
    state_dim = first_env.observation_space_shape[0]
    action_dim = first_env.action_space_n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        config=config,
    )

    global_step = 0

    # Entrenamiento nivel por nivel
    for level_idx, ((level_name, env), level_episodes) in enumerate(
        zip(levels, episodes_schedule)
    ):
        print(
            f"\n=== Training on {level_name} (grid {env.width}x{env.height}) ==="
        )

        # Comprobamos si este nivel tiene algún tipo de randomización
        is_random_level = bool(
            getattr(env, "random_layout", False)
            or getattr(env, "randomize_item_only", False)
            or getattr(env, "randomize_item_target_only", False)
        )

        all_rewards: List[float] = []
        reward_window: List[float] = []
        success_window: List[float] = []

        best_success: float = -1.0
        best_state_dict = None

        for episode in range(level_episodes):
            state = env.reset()

            done = False
            episode_reward = 0.0
            episode_success = 0.0

            while not done:
                # Epsilon-greedy con posible epsilon mínimo más alto en niveles random
                epsilon = get_epsilon(config, global_step)
                if is_random_level:
                    epsilon = max(0.2, epsilon)  # mantiene exploración mínima

                action = agent.select_action(state, epsilon)
                next_state, reward, done, info = env.step(action)


                # Guardamos la transición
                agent.replay_buffer.push(state, action, reward, next_state, done)

                # Actualizamos la red
                loss = agent.update(config.batch_size, config.gamma)

                state = next_state
                episode_reward += reward
                global_step += 1

                # Actualizamos la red objetivo periódicamente
                if global_step % config.target_update_freq == 0:
                    agent.update_target()

                # Guardamos si el episodio ha sido éxito
                if done and info.get("success", False):
                    episode_success = 1.0

            # Al terminar el episodio:
            all_rewards.append(episode_reward)
            reward_window.append(episode_reward)
            success_window.append(episode_success)

            if len(reward_window) > 10:
                reward_window.pop(0)
            if len(success_window) > 50:
                success_window.pop(0)

            # Estadísticas y logging
            if (episode + 1) % 10 == 0:
                avg_reward_10 = float(np.mean(reward_window))
                success_rate_10 = float(np.mean(success_window[-10:]))
                success_rate_50 = float(np.mean(success_window))

                print(
                    f"[{level_name}] Episode {episode+1}/{level_episodes} - "
                    f"Reward (last 10 avg): {avg_reward_10:.2f} | "
                    f"Success rate (last 10): {success_rate_10:.2f}"
                )

                # Actualizamos mejor modelo si mejora el success_rate (ventana 50)
                if success_rate_50 > best_success:
                    best_success = success_rate_50
                    best_state_dict = copy.deepcopy(agent.q_net.state_dict())

        # Al final del nivel: restauramos el mejor estado (si existe) y lo guardamos
        if best_state_dict is not None:
            agent.q_net.load_state_dict(best_state_dict)
            agent.update_target()
            torch.save(
                agent.q_net.state_dict(),
                f"dqn_model_curriculum_level_{level_idx}_best.pth",
            )
            print(
                f"Saved BEST checkpoint for {level_name} with success_rate_50 = {best_success:.2f}"
            )
        else:
            # No hubo ningún episodio de éxito, guardamos el último por si acaso
            torch.save(
                agent.q_net.state_dict(),
                f"dqn_model_curriculum_level_{level_idx}_last.pth",
            )
            print(
                f"No successful episodes in {level_name}, saved LAST checkpoint only."
            )

    # Al terminar todos los niveles, guardamos el modelo final
    torch.save(agent.q_net.state_dict(), "dqn_model_curriculum_final.pth")
    print(
        "\n=== Curriculum training finished. Model saved as dqn_model_curriculum_final.pth ==="
    )


if __name__ == "__main__":
    train_curriculum()
