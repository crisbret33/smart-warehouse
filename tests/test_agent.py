from warehouse_rl.agents.dqn_agent import DQNAgent
from warehouse_rl.utils.config import TrainingConfig
import numpy as np

def test_agent_init_and_action():
    config = TrainingConfig()
    agent = DQNAgent(state_dim=3, action_dim=6, config=config)
    action = agent.select_action(np.array([0,0,0], dtype=float), epsilon=0.0)
    assert 0 <= action < 6
