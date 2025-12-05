from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from warehouse_rl.envs.warehouse_env import WarehouseEnv


@dataclass
class LevelSpec:
    """Especificación de un nivel randomizado del curriculum."""
    name: str
    width: int
    height: int
    num_obstacles: int
    min_manhattan_item_target: int


def get_curriculum_envs() -> List[Tuple[str, WarehouseEnv]]:
    """
    Devuelve una lista de (level_name, env) para el curriculum:

    - Level 0: 5x5, sin obstáculos, estático, fácil.
    - Level 1: 5x5, con obstáculos fijos, estático.
    - Level 2: 5x5, mismos obstáculos y target fijo, item random.
    - Level 3: 5x5, item y obstáculos random, target fijo.
    - Level 4: 6x6, pocos obstáculos, random layout completo.
    - Level 5: 8x8, más obstáculos, random layout completo.
    - Level 6: 10x10, muchos obstáculos, random layout completo.
    """

    envs: List[Tuple[str, WarehouseEnv]] = []

    # ------------------------------------------
    # LEVEL 0: 5x5 sin obstáculos, estático, fácil
    # ------------------------------------------
    level0_name = "Level 0: 5x5, sin obstáculos (estático, fácil)"
    env0 = WarehouseEnv(
        width=5,
        height=5,
        random_layout=False,
        randomize_item_only=False,
        randomize_item_target_only=False,
    )
    env0.obstacles = set()
    env0.item_pos = np.array([4, 4], dtype=int)   # esquina inferior derecha
    env0.target_pos = np.array([4, 0], dtype=int) # esquina superior derecha
    envs.append((level0_name, env0))

    # ------------------------------------------
    # LEVEL 1: 5x5 con obstáculos fijos, layout estático
    # ------------------------------------------
    level1_name = "Level 1: 5x5, con obstáculos (estático)"
    env1 = WarehouseEnv(
        width=5,
        height=5,
        random_layout=False,
        randomize_item_only=False,
        randomize_item_target_only=False,
    )
    env1.obstacles = {
        (2, 1),
        (2, 2),
        (2, 3),
    }
    env1.item_pos = np.array([0, 4], dtype=int)   # esquina inferior izquierda
    env1.target_pos = np.array([4, 4], dtype=int) # esquina inferior derecha
    envs.append((level1_name, env1))

    # ------------------------------------------
    # LEVEL 2: 5x5, mismos obstáculos, target fijo, item random
    # ------------------------------------------
    level2_name = "Level 2: 5x5, item random, target fijo"
    env2 = WarehouseEnv(
        width=5,
        height=5,
        random_layout=False,          # no randomizamos todo el layout
        randomize_item_only=True,     # SOLO el item se randomiza en reset()
        randomize_item_target_only=False,
    )
    env2.obstacles = set(env1.obstacles)
    env2.target_pos = np.array([4, 4], dtype=int)
    env2.item_pos = np.array([1, 4], dtype=int)   # valor inicial, luego se randomiza en reset()
    envs.append((level2_name, env2))

    # ------------------------------------------
    # LEVEL 3: 5x5, item y obstáculos random, target fijo
    # ------------------------------------------
    level3_name = "Level 3: 5x5, item y obstáculos random, target fijo"
    env3 = WarehouseEnv(
        width=5,
        height=5,
        random_layout=False,                    # no randomizamos todo
        randomize_item_only=False,
        randomize_item_target_only=False,
        randomize_item_and_obstacles_only=True  # 👈 NUEVO modo
    )
    # target fijo (por ejemplo, esquina inferior derecha como en L1/L2)
    env3.target_pos = np.array([4, 4], dtype=int)
    # item_pos inicial da igual, se sobrescribe en reset()
    env3.item_pos = np.array([1, 4], dtype=int)
    # obstáculos iniciales tampoco importan mucho, se sobrescriben en reset()
    env3.obstacles = set()
    envs.append((level3_name, env3))

    # ------------------------------------------
    # LEVELS 4–6: random layout completo, tamaños crecientes
    # ------------------------------------------
    randomized_specs: List[LevelSpec] = [
        LevelSpec(
            name="Level 4: 6x6, pocos obstáculos (randomized)",
            width=6,
            height=6,
            num_obstacles=2,
            min_manhattan_item_target=4,
        ),
        LevelSpec(
            name="Level 5: 8x8, varios obstáculos (randomized)",
            width=8,
            height=8,
            num_obstacles=6,
            min_manhattan_item_target=6,
        ),
        LevelSpec(
            name="Level 6: 10x10, muchos obstáculos (randomized)",
            width=10,
            height=10,
            num_obstacles=12,
            min_manhattan_item_target=8,
        ),
    ]

    for spec in randomized_specs:
        env = WarehouseEnv(
            width=spec.width,
            height=spec.height,
            random_layout=True,                 # ❗ domain randomization activado (obstáculos+item+target)
            num_obstacles=spec.num_obstacles,
            min_manhattan_item_target=spec.min_manhattan_item_target,
            randomize_item_only=False,
            randomize_item_target_only=False,
        )
        envs.append((spec.name, env))

    return envs
