from dataclasses import dataclass

@dataclass
class TrainingConfig:
    episodes: int = 1000
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: int = 300
    batch_size: int = 64
    lr: float = 1e-3
    replay_buffer_size: int = 50_000
    target_update_freq: int = 100
