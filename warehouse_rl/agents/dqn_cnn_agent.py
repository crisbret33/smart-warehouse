import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from warehouse_rl.utils.ConvQNetwork import ConvQNetwork
#from warehouse_rl.agents.replay_buffer import ReplayBuffer




class DQNAgentCNN:
    """
    DQN basado en CNN, diseñado para observar la cuadrícula
    en formato (C, H, W) en vez de un vector plano.
    """
    def __init__(self, obs_channels: int, action_dim: int, config):
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Redes principal y objetivo
        self.q_net = ConvQNetwork(obs_channels, action_dim).to(self.device)
        self.target_net = ConvQNetwork(obs_channels, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        # Hiperparámetros
        self.gamma = config.gamma
        self.batch_size = config.batch_size
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config.lr)

        # Replay buffer externo (ya lo tienes implementado)
        #self.replay_buffer = config.replay_buffer
        #self.replay_buffer = ReplayBuffer(config.replay_buffer_size)

    def select_action(self, state_grid: np.ndarray, epsilon: float) -> int:
        """
        state_grid = np.array con shape (C, H, W)
        """
        if np.random.rand() < epsilon:
            return np.random.randint(self.action_dim)

        state_t = torch.from_numpy(state_grid).float().unsqueeze(0).to(self.device)  # [1, C, H, W]
        with torch.no_grad():
            q_values = self.q_net(state_t)
        return int(q_values.argmax().item())

    def update(self):
        """
        Un paso de entrenamiento DQN con target network.
        """
        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.from_numpy(states).float().to(self.device)
        next_states_t = torch.from_numpy(next_states).float().to(self.device)
        actions_t = torch.from_numpy(actions).long().to(self.device)
        rewards_t = torch.from_numpy(rewards).float().to(self.device)
        dones_t = torch.from_numpy(dones).float().to(self.device)

        # Q(s,a)
        q_values = self.q_net(states_t)
        q_sa = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Q targets
        with torch.no_grad():
            q_next = self.target_net(next_states_t).max(dim=1)[0]
            targets = rewards_t + self.gamma * (1 - dones_t) * q_next

        loss = nn.MSELoss()(q_sa, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        """
        Copiar pesos a la red objetivo
        """
        self.target_net.load_state_dict(self.q_net.state_dict())
