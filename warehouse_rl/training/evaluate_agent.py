import torch
import time

from warehouse_rl.envs.warehouse_env import WarehouseEnv
from warehouse_rl.agents.dqn_agent import DQNAgent
from warehouse_rl.utils.config import TrainingConfig


def evaluate_trained_agent(model_path="dqn_model.pth", render=False):
    # 1. Cargar config y entorno
    config = TrainingConfig()
    env = WarehouseEnv()

    # 2. Crear agente sin entrenamiento
    agent = DQNAgent(
        state_dim=env.observation_space_shape[0],
        action_dim=env.action_space_n,
        config=config
    )

    # 3. Cargar pesos entrenados
    agent.q_net.load_state_dict(torch.load(model_path))
    agent.q_net.eval()

    # 4. Ejecutar episodio sin exploración (epsilon = 0)
    state = env.reset()
    done = False
    total_reward = 0.0
    step = 0
    while not done:
        # acción greedy (con poca exploración)
        action = agent.select_action(state, epsilon=0.1)
        next_state, reward, done, _ = env.step(action)

        total_reward += reward
        state = next_state
        step += 1

        if render:
            print(f"\nStep {step}: Action={action}, Reward={reward}")
            env.render()
            time.sleep(0.3)  # pausa para que puedas verlo


    print("\n--- Evaluation finished ---")
    print(f"Total reward: {total_reward}")
    print(f"Steps taken: {step}")

    return total_reward


if __name__ == "__main__":
    evaluate_trained_agent(render=True)
