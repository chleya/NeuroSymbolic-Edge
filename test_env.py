import sys
sys.path.insert(0, 'F:/NeuroSymbolic-Edge/experiments/minimal_demo')
from env import SimpleACEnv

print('Testing SimpleACEnv...')
env = SimpleACEnv()
obs, info = env.reset()
print(f'Initial state: {obs}, info: {info}')

for i in range(5):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f'Step {i+1}: action={action}, reward={reward:.1f}, accuracy={info["accuracy"]:.1%}')

print()
print('OK - Environment test passed!')
