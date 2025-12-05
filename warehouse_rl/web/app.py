from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
import torch
import os

from warehouse_rl.envs.warehouse_env import WarehouseEnv
from warehouse_rl.agents.dqn_agent import DQNAgent
from warehouse_rl.utils.config import TrainingConfig
from warehouse_rl.curriculum.levels import get_curriculum_envs

app = FastAPI(title="Smart Warehouse Agent UI")

# --- Config + curriculum levels ---

config = TrainingConfig()
levels = get_curriculum_envs()  # List[Tuple[str, WarehouseEnv]]

# Estado global
env: WarehouseEnv | None = None
agent: DQNAgent | None = None
current_state = None
episode_done: bool = False
episode_return: float = 0.0
current_level_idx: int = 0
current_level_name: str = ""


def init_level(level_idx: int):
    """
    Inicializa env + agent para el nivel dado y carga el checkpoint
    dqn_model_curriculum_level_{idx}_best.pth (si existe).
    """
    global env, agent, current_state, episode_done, episode_return
    global current_level_idx, current_level_name

    # Clamp de seguridad
    if level_idx < 0:
        level_idx = 0
    if level_idx >= len(levels):
        level_idx = len(levels) - 1

    level_name, level_env = levels[level_idx]
    current_level_idx = level_idx
    current_level_name = level_name

    # Usamos el env del curriculum
    env = level_env

    # Creamos agente con las dims del env
    state_dim = env.observation_space_shape[0]
    action_dim = env.action_space_n
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        config=config,
    )

    # Intentamos cargar el modelo entrenado de ese nivel
    model_path = f"dqn_model_curriculum_level_{level_idx}_best.pth"
    if os.path.exists(model_path):
        print(f"[UI] Cargando modelo: {model_path}")
        agent.q_net.load_state_dict(torch.load(model_path, map_location="cpu"))
        agent.q_net.eval()
    else:
        print(f"[UI] WARNING: no se encontró {model_path}, el agente estará sin entrenar.")

    # Reset episodio
    current_state = env.reset()
    episode_done = False
    episode_return = 0.0


# Inicializamos nivel 0 por defecto al arrancar la app
init_level(0)


def build_grid_state():
    """Convierte el estado interno del entorno en una estructura para el frontend."""
    grid = [["." for _ in range(env.width)] for _ in range(env.height)]

    # Obstáculos
    if hasattr(env, "obstacles"):
        for (ox, oy) in env.obstacles:
            if 0 <= ox < env.width and 0 <= oy < env.height:
                grid[oy][ox] = "#"

    # Target
    tx, ty = env.target_pos
    grid[ty][tx] = "T"

    # Item (si no se ha entregado y no lo tiene el agente)
    ix, iy = env.item_pos
    if not env.has_item and not getattr(env, "item_delivered", False):
        grid[iy][ix] = "I"

    # Agente
    ax, ay = env.agent_pos
    grid[ay][ax] = "A"

    return {
        "grid": grid,
        "agent_pos": env.agent_pos.tolist(),
        "item_pos": env.item_pos.tolist(),
        "target_pos": env.target_pos.tolist(),
        "has_item": env.has_item,
        "item_delivered": getattr(env, "item_delivered", False),
        "steps": env.steps,
        "level_idx": current_level_idx,
        "level_name": current_level_name,
        "width": env.width,
        "height": env.height,
    }


# --- Endpoints API ---


@app.get("/api/state")
def get_state():
    """Devuelve el estado actual del entorno."""
    return JSONResponse(build_grid_state())


@app.get("/api/levels")
def get_levels():
    """Devuelve la lista de niveles disponibles + cuál está activo."""
    level_infos = []
    for idx, (name, env_cfg) in enumerate(levels):
        model_path = f"dqn_model_curriculum_level_{idx}_best.pth"
        level_infos.append(
            {
                "index": idx,
                "name": name,
                "width": env_cfg.width,
                "height": env_cfg.height,
                "model_exists": os.path.exists(model_path),
            }
        )

    return JSONResponse(
        {
            "levels": level_infos,
            "current_level_idx": current_level_idx,
        }
    )


@app.post("/api/set_level")
async def set_level(payload: dict):
    """Cambia de nivel (reinicia env + carga modelo de ese nivel)."""
    level_idx = int(payload.get("level_idx", 0))
    init_level(level_idx)

    state = build_grid_state()
    state["done"] = False
    state["reward"] = 0.0
    state["episode_return"] = 0.0
    return JSONResponse(state)


@app.post("/api/reset")
def reset_env():
    """Resetea el entorno a su estado inicial (nivel actual)."""
    global current_state, episode_done, episode_return
    current_state = env.reset()
    episode_done = False
    episode_return = 0.0
    state = build_grid_state()
    state["done"] = False
    state["reward"] = 0.0
    state["episode_return"] = 0.0
    return JSONResponse(state)


@app.post("/api/step")
def step_agent():
    """Da un paso usando la política entrenada (greedy, sin exploración)."""
    global current_state, episode_done, episode_return

    # Si el episodio ya ha terminado, no avanzamos más
    if episode_done:
        state_data = build_grid_state()
        state_data["action"] = None
        state_data["reward"] = 0.0
        state_data["done"] = True
        state_data["episode_return"] = episode_return
        return JSONResponse(state_data)

    # acción greedy (epsilon = 0.0)
    action = agent.select_action(current_state, epsilon=0.0)
    next_state, reward, done, _ = env.step(action)
    current_state = next_state

    episode_return += float(reward)
    if done:
        episode_done = True

    state_data = build_grid_state()
    state_data["action"] = int(action)
    state_data["reward"] = float(reward)          # reward del último paso
    state_data["done"] = bool(done)
    state_data["episode_return"] = episode_return # recompensa acumulada
    return JSONResponse(state_data)


# --- Página HTML sencilla con JS embebido ---


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Smart Warehouse Agent</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
        }
        #grid {
            margin-top: 20px;
            font-family: monospace;
        }
        table {
            border-collapse: collapse;
        }
        td {
            width: 28px;
            height: 28px;
            text-align: center;
            border: 1px solid #ccc;
        }
        .cell-A { background-color: #4caf50; color: white; }  /* Agent */
        .cell-I { background-color: #ff9800; color: white; }  /* Item */
        .cell-T { background-color: #2196f3; color: white; }  /* Target */
        .cell-# { background-color: #424242; color: white; }  /* Obstacle */
        .cell-dot { background-color: #fafafa; }
        #info {
            margin-top: 10px;
        }
        button {
            margin-right: 10px;
            padding: 6px 12px;
        }
        #controls {
            margin-bottom: 10px;
        }
        #levelSelect {
            margin-right: 10px;
        }
    </style>
</head>
<body>
    <h1>Smart Warehouse Agent</h1>
    <p>Visualización interactiva del agente entrenado en distintos niveles del curriculum.</p>

    <div id="controls">
        <label for="levelSelect">Nivel:</label>
        <select id="levelSelect" onchange="changeLevel()">
        </select>

        <button onclick="resetEnv()">Reset</button>
        <button id="stepBtn" onclick="stepAgent()">Next step (agent)</button>
    </div>

    <div id="info"></div>
    <div id="grid"></div>

    <script>
        async function fetchLevels() {
            const res = await fetch('/api/levels');
            const data = await res.json();
            const select = document.getElementById('levelSelect');
            select.innerHTML = '';

            data.levels.forEach(lvl => {
                const opt = document.createElement('option');
                opt.value = lvl.index;
                opt.text = lvl.index + ' - ' + lvl.name + ` (${lvl.width}x${lvl.height})` +
                           (lvl.model_exists ? '' : ' [NO MODEL]');
                select.appendChild(opt);
            });

            if (data.current_level_idx !== undefined) {
                select.value = data.current_level_idx;
            }
        }

        async function changeLevel() {
            const select = document.getElementById('levelSelect');
            const idx = parseInt(select.value);
            const res = await fetch('/api/set_level', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ level_idx: idx })
            });
            const data = await res.json();
            render(data);
        }

        async function fetchState() {
            const res = await fetch('/api/state');
            const data = await res.json();
            render(data);
        }

        async function resetEnv() {
            const res = await fetch('/api/reset', { method: 'POST' });
            const data = await res.json();
            render(data);
        }

        async function stepAgent() {
            const res = await fetch('/api/step', { method: 'POST' });
            const data = await res.json();
            render(data);
        }

        function render(data) {
            const gridDiv = document.getElementById('grid');
            const infoDiv = document.getElementById('info');

            const grid = data.grid;
            let html = '<table>';
            for (let y = 0; y < grid.length; y++) {
                html += '<tr>';
                for (let x = 0; x < grid[0].length; x++) {
                    const cell = grid[y][x];
                    let cls = 'cell-dot';
                    if (cell === 'A') cls = 'cell-A';
                    else if (cell === 'I') cls = 'cell-I';
                    else if (cell === 'T') cls = 'cell-T';
                    else if (cell === '#') cls = 'cell-#';
                    html += `<td class="${cls}">${cell === '.' ? '' : cell}</td>`;
                }
                html += '</tr>';
            }
            html += '</table>';
            gridDiv.innerHTML = html;

            let infoText = `Level ${data.level_idx}: ${data.level_name} | Grid: ${data.width}x${data.height} | Steps: ${data.steps} | Has item: ${data.has_item} | Delivered: ${data.item_delivered}`;
            if (data.action !== undefined) {
                const rewardStr = (data.reward !== undefined) ? data.reward.toFixed(3) : "0.000";
                const epRetStr = (data.episode_return !== undefined) ? data.episode_return.toFixed(3) : "0.000";
                infoText += ` | Last action: ${data.action !== null ? data.action : "-"} | Reward(step): ${rewardStr} | Episode return: ${epRetStr} | Done: ${data.done}`;
            }
            infoDiv.innerText = infoText;

            // Desactivar botón de step si el episodio ha terminado
            const stepBtn = document.getElementById("stepBtn");
            if (stepBtn) {
                stepBtn.disabled = data.done === true;
            }
        }

        // Inicialización
        (async () => {
            await fetchLevels();
            await fetchState();
        })();
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE
