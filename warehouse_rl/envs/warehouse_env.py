import numpy as np
from collections import deque


class WarehouseEnv:
    """Grid-based warehouse environment with optional domain randomization.

    Agent moves in a grid, picks up an item, delivers it to a target.
    State (7 dims, normalized):
        [agent_x, agent_y, has_item, item_x, item_y, target_x, target_y]
        - coordinates are normalized to [0, 1]
        - has_item is 0.0 or 1.0
    Actions:
        0 = up
        1 = down
        2 = left
        3 = right
        4 = pickup
        5 = drop
    """

    def __init__(
        self,
        width: int = 10,
        height: int = 10,
        random_layout: bool = False,
        num_obstacles: int | None = None,
        min_manhattan_item_target: int = 6,
        randomize_item_only: bool = False,
        randomize_item_target_only: bool = False,
        randomize_item_and_obstacles_only: bool = False,  # 👈 NUEVO
    ):
        self.width = width
        self.height = height
        self.action_space_n = 6

        # Ahora el estado tiene 7 dimensiones
        # [agent_x, agent_y, has_item, item_x, item_y, target_x, target_y]
        self.observation_space_shape = (7,)

        # Configuración de randomización
        self.random_layout = random_layout              # randomiza obstáculos + item + target
        self.randomize_item_only = randomize_item_only  # randomiza SOLO el item
        self.randomize_item_target_only = randomize_item_target_only  # item + target, obstáculos fijos
        self.randomize_item_and_obstacles_only = randomize_item_and_obstacles_only  # 👈 item + obstáculos, target fijo

        self.num_obstacles_cfg = num_obstacles
        self.min_manhattan_item_target = min_manhattan_item_target

        # Atributos del entorno
        self.obstacles: set[tuple[int, int]] = set()
        self.agent_pos = np.array([0, 0], dtype=int)
        self.item_pos = np.array([self.width - 1, self.height - 1], dtype=int)
        self.target_pos = np.array([self.width - 1, 0], dtype=int)
        self.has_item = False
        self.item_delivered = False
        self.steps = 0

        # Layout fijo por defecto (para entrenamiento simple o la UI)
        # Solo se aplica si no hay ningún modo de randomización activado
        if (
            not self.random_layout
            and not self.randomize_item_only
            and not self.randomize_item_target_only
            and not self.randomize_item_and_obstacles_only          # 👈 añadido
        ):
            # Este layout está pensado para grids más grandes (ej. 10x10).
            # Si el grid es más pequeño, simplemente algunas coords quedan fuera y no se usan.
            self.obstacles = {
                (3, 1), (3, 2), (3, 3), (3, 4),
                (5, 6), (6, 6), (7, 6), (8, 6),
                (1, 8), (2, 8), (2, 9),
                (6, 3), (7, 3),
                (9, 6),
            }
            self.item_pos = np.array([self.width - 1, self.height - 1], dtype=int)
            self.target_pos = np.array([self.width - 1, 0], dtype=int)

    # --------- Domain randomization helpers ---------

    def _has_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        obstacles: set[tuple[int, int]],
    ) -> bool:
        """Comprueba si hay un camino (4-direcciones) entre start y goal sin atravesar obstáculos."""
        if start == goal:
            return True

        W, H = self.width, self.height
        q = deque([start])
        visited = {start}

        while q:
            x, y = q.popleft()
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                if (nx, ny) in obstacles:
                    continue
                if (nx, ny) in visited:
                    continue

                if (nx, ny) == goal:
                    return True

                visited.add((nx, ny))
                q.append((nx, ny))

        return False

    def _randomize_layout(self):
        """Genera obstáculos, item y target aleatorios respetando restricciones
        y asegurando que el layout sea resoluble:
            - hay camino desde (0,0) hasta el item
            - hay camino desde el item hasta el target
        """
        all_cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        start = (0, 0)

        # nº de obstáculos aproximado
        if self.num_obstacles_cfg is None:
            approx = int(0.15 * self.width * self.height)
            num_obstacles = max(0, approx)
        else:
            num_obstacles = self.num_obstacles_cfg

        # Intentamos varios layouts hasta encontrar uno válido
        for _ in range(100):
            candidate_cells = [c for c in all_cells if c != start]
            np.random.shuffle(candidate_cells)

            obstacles = set(candidate_cells[:num_obstacles])

            # celdas libres (sin obstáculos y distinto de start)
            free_cells = [c for c in all_cells if c not in obstacles and c != start]
            if len(free_cells) < 2:
                # por seguridad, este layout no sirve
                continue

            # elegimos item
            item = free_cells[np.random.randint(len(free_cells))]
            free_cells.remove(item)

            # target, intentando que esté alejado del item
            far_cells = [
                c for c in free_cells
                if abs(c[0] - item[0]) + abs(c[1] - item[1]) >= self.min_manhattan_item_target
            ]
            if len(far_cells) == 0:
                target = free_cells[np.random.randint(len(free_cells))]
            else:
                target = far_cells[np.random.randint(len(far_cells))]

            # comprobamos si hay camino start -> item y item -> target
            if (
                self._has_path(start, item, obstacles)
                and self._has_path(item, target, obstacles)
            ):
                self.obstacles = obstacles
                self.item_pos = np.array(item, dtype=int)
                self.target_pos = np.array(target, dtype=int)
                return

        # Fallback: si tras muchos intentos no encontramos layout válido,
        # usamos un layout sin obstáculos "fácil"
        self.obstacles = set()
        self.item_pos = np.array([self.width - 1, self.height - 1], dtype=int)
        self.target_pos = np.array([self.width - 1, 0], dtype=int)

    def _randomize_item_only(self):
        """Randomiza SOLO el item; target y obstáculos se mantienen."""
        all_cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        start = (0, 0)

        blocked = set(self.obstacles)
        blocked.add(start)
        blocked.add(tuple(self.target_pos.tolist()))

        free_cells = [c for c in all_cells if c not in blocked]

        if not free_cells:
            return

        item = free_cells[np.random.randint(len(free_cells))]
        self.item_pos = np.array(item, dtype=int)

    def _randomize_item_and_target_only(self):
        """Randomiza item y target, manteniendo los obstáculos fijos."""
        all_cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        start = (0, 0)

        blocked_for_item = set(self.obstacles)
        blocked_for_item.add(start)

        # Primero elegimos el item
        free_for_item = [c for c in all_cells if c not in blocked_for_item]
        if not free_for_item:
            return

        item = free_for_item[np.random.randint(len(free_for_item))]

        # Ahora elegimos el target, evitando obstáculos, start y la posición del item
        blocked_for_target = set(self.obstacles)
        blocked_for_target.add(start)
        blocked_for_target.add(item)

        free_for_target = [c for c in all_cells if c not in blocked_for_target]

        # Intentamos que item y target estén separados al menos min_manhattan_item_target
        far_cells = [
            c for c in free_for_target
            if abs(c[0] - item[0]) + abs(c[1] - item[1]) >= self.min_manhattan_item_target
        ]
        if far_cells:
            target = far_cells[np.random.randint(len(far_cells))]
        elif free_for_target:
            target = free_for_target[np.random.randint(len(free_for_target))]
        else:
            # En caso extremo, dejamos el target donde estaba
            target = tuple(self.target_pos.tolist())

        self.item_pos = np.array(item, dtype=int)
        self.target_pos = np.array(target, dtype=int)

    def _randomize_item_and_obstacles_only(self):
        """
        Randomiza item y obstáculos, manteniendo el target fijo (self.target_pos).
        Asegura que:
          - hay camino desde (0,0) al item
          - hay camino desde el item al target fijo
        """
        all_cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        start = (0, 0)
        fixed_target = tuple(self.target_pos.tolist())

        # nº de obstáculos aproximado
        if self.num_obstacles_cfg is None:
            approx = int(0.15 * self.width * self.height)
            num_obstacles = max(0, approx)
        else:
            num_obstacles = self.num_obstacles_cfg

        for _ in range(100):
            # No ponemos obstáculos en start ni en el target fijo
            candidate_cells = [c for c in all_cells if c not in (start, fixed_target)]
            np.random.shuffle(candidate_cells)

            obstacles = set(candidate_cells[:num_obstacles])

            # celdas libres (sin obstáculos, distintas de start/target)
            free_cells = [
                c for c in all_cells
                if c not in obstacles and c != start and c != fixed_target
            ]
            if len(free_cells) == 0:
                continue

            # elegimos item
            item = free_cells[np.random.randint(len(free_cells))]

            # Comprobamos caminos
            if (
                self._has_path(start, item, obstacles)
                and self._has_path(item, fixed_target, obstacles)
            ):
                self.obstacles = obstacles
                self.item_pos = np.array(item, dtype=int)
                # target se mantiene fijo
                self.target_pos = np.array(fixed_target, dtype=int)
                return

        # Fallback: sin obstáculos, item cerca del target
        self.obstacles = set()
        self.item_pos = np.array([self.width - 1, self.height - 1], dtype=int)
        # target se deja como estuviera

    # --------- Core API ---------

    def reset(self):
        """Resetea episodio; puede randomizar todo el layout o sólo parte de él."""
        if self.random_layout:
            self._randomize_layout()
        elif self.randomize_item_target_only:
            self._randomize_item_and_target_only()
        elif self.randomize_item_and_obstacles_only:
            self._randomize_item_and_obstacles_only()
        elif self.randomize_item_only:
            self._randomize_item_only()

        self.agent_pos = np.array([0, 0], dtype=int)
        self.has_item = False
        self.item_delivered = False
        self.steps = 0
        return self._get_obs()

    def _get_obs(self):
        """Devuelve el estado normalizado [0,1] en 7 dimensiones."""
        # Evitar división por 0 por si width/height = 1 (no es tu caso, pero por seguridad)
        w_norm = max(1, self.width - 1)
        h_norm = max(1, self.height - 1)

        return np.array(
            [
                self.agent_pos[0] / w_norm,
                self.agent_pos[1] / h_norm,
                float(self.has_item),
                self.item_pos[0] / w_norm,
                self.item_pos[1] / h_norm,
                self.target_pos[0] / w_norm,
                self.target_pos[1] / h_norm,
            ],
            dtype=np.float32,
        )

    def _is_obstacle(self, x: int, y: int) -> bool:
        return (x, y) in self.obstacles

    def step(self, action: int):
        self.steps += 1
        reward = -0.01
        done = False
        info = {"success": False}

        old_pos = self.agent_pos.copy()

        if action in (0, 1, 2, 3):
            self._move(action)
            # Penalización extra si intenta moverse y no avanza (pared u obstáculo)
            if np.array_equal(self.agent_pos, old_pos):
                reward -= 0.01

        elif action == 4:  # pickup
            if (
                not self.has_item
                and not self.item_delivered
                and np.array_equal(self.agent_pos, self.item_pos)
            ):
                self.has_item = True
                reward += 2.0

        elif action == 5:  # drop
            if self.has_item and np.array_equal(self.agent_pos, self.target_pos):
                self.has_item = False
                self.item_delivered = True
                reward += 5.0
                done = True
                info["success"] = True

        # TODO: Añadir recompensa si se acerca al objetivo

        if self.steps >= 300:
            done = True

        return self._get_obs(), reward, done, info

    def _move(self, action: int):
        new_pos = self.agent_pos.copy()

        if action == 0:   # up
            new_pos[1] = max(0, new_pos[1] - 1)
        elif action == 1: # down
            new_pos[1] = min(self.height - 1, new_pos[1] + 1)
        elif action == 2: # left
            new_pos[0] = max(0, new_pos[0] - 1)
        elif action == 3: # right
            new_pos[0] = min(self.width - 1, new_pos[0] + 1)

        if not self._is_obstacle(int(new_pos[0]), int(new_pos[1])):
            self.agent_pos = new_pos

    def render(self):
        """Visualización ASCII."""
        grid = [["." for _ in range(self.width)] for _ in range(self.height)]

        for (ox, oy) in self.obstacles:
            if 0 <= ox < self.width and 0 <= oy < self.height:
                grid[oy][ox] = "#"

        ax, ay = self.agent_pos
        ix, iy = self.item_pos
        tx, ty = self.target_pos

        grid[ty][tx] = "T"

        if not self.has_item and not self.item_delivered:
            grid[iy][ix] = "I"

        grid[ay][ax] = "A"

        print("\nWarehouse:")
        for row in grid:
            print(" ".join(row))
        print(
            f"Agent pos: {self.agent_pos}, "
            f"Has item: {self.has_item}, Delivered: {self.item_delivered}, Steps: {self.steps}"
        )
