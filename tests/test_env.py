from warehouse_rl.envs.warehouse_env import WarehouseEnv

def test_env_basic_step():
    env = WarehouseEnv()
    state = env.reset()
    next_state, reward, done, info = env.step(0)
    assert next_state.shape[0] == 3
