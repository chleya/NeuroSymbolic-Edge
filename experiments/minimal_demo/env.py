"""
Simple Air Conditioning Environment for NeuroSymbolic-Edge Demo
智能空调环境 - 强化学习环境
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SimpleACEnv(gym.Env):
    """
    简单智能空调环境
    
    状态空间：温度(5级) × 是否有人(2) = 10个离散状态
    动作空间：0=关空调, 1=开空调, 2=待机
    
    奖励设计：
    - 正确决策：+1
    - 错误决策：-1
    - 浪费惩罚（无人时开空调）：-2
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(self, render_mode: str = 'human'):
        super().__init__()
        
        # 温度离散化为5级：0=冷(<18), 1=凉爽(18-22), 2=舒适(22-26), 3=热(26-30), 4=很热(>30)
        self.temperature_levels = 5
        
        # 是否有人：0=无人, 1=有人
        self.person_states = 2
        
        # 状态空间：discrete(10)
        self.observation_space = spaces.Discrete(10)
        
        # 动作空间：0=关, 1=开, 2=待机
        self.action_space = spaces.Discrete(3)
        
        # 渲染模式
        self.render_mode = render_mode
        
        # 内部状态
        self._temperature = 2  # 初始温度级别
        self._person_present = 1  # 初始有人
        self._step_count = 0
        self._total_reward = 0
        self._correct_decisions = 0
        
        # 目标策略（理想情况）
        self._target_policy = self._compute_target_policy()
    
    def _compute_target_policy(self) -> dict:
        """计算目标策略"""
        policy = {}
        for temp in range(self.temperature_levels):
            for person in range(self.person_states):
                state = temp * 2 + person
                
                if person == 0:  # 无人
                    # 无人时应该关空调
                    policy[state] = 0  # 关
                else:  # 有人
                    if temp <= 1:  # 冷/凉爽
                        policy[state] = 0  # 关或待机
                    elif temp >= 3:  # 热/很热
                        policy[state] = 1  # 开
                    else:  # 舒适
                        policy[state] = 2  # 待机
        return policy
    
    def _get_obs(self) -> int:
        """获取当前观察（状态编号）"""
        return self._temperature * 2 + self._person_present
    
    def reset(self, seed=None, options=None):
        """重置环境"""
        super().reset(seed=seed)
        
        # 随机初始化
        self._temperature = self.np_random.integers(0, self.temperature_levels)
        self._person_present = self.np_random.integers(0, self.person_states)
        self._step_count = 0
        self._total_reward = 0
        self._correct_decisions = 0
        
        return self._get_obs(), {'temperature': self._temperature, 'person': self._person_present}
    
    def step(self, action: int):
        """执行一步"""
        self._step_count += 1
        
        # 计算奖励
        target_action = self._target_policy[self._get_obs()]
        
        if action == target_action:
            reward = 1.0
            self._correct_decisions += 1
        else:
            reward = -1.0
            
            # 额外惩罚：无人时开空调
            if self._person_present == 0 and action == 1:
                reward = -2.0
        
        self._total_reward += reward
        
        # 随机更新环境（温度变化、人员进出）
        if np.random.random() < 0.3:  # 30%概率温度变化
            change = np.random.randint(-1, 2)
            self._temperature = max(0, min(self.temperature_levels - 1, self._temperature + change))
        
        if np.random.random() < 0.2:  # 20%概率人员变化
            self._person_present = 1 - self._person_present
        
        # 计算准确率
        accuracy = self._correct_decisions / self._step_count if self._step_count > 0 else 0
        
        info = {
            'temperature': self._temperature,
            'person': self._person_present,
            'target_action': target_action,
            'accuracy': accuracy,
            'cumulative_reward': self._total_reward
        }
        
        # 最多5000步
        terminated = False
        truncated = self._step_count >= 5000
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def render(self):
        """渲染环境状态"""
        if self.render_mode == 'human':
            temp_names = ['冷', '凉爽', '舒适', '热', '很热']
            person_status = '有人' if self._person_present else '无人'
            
            print(f"步数: {self._step_count:5d} | "
                  f"温度: {temp_names[self._temperature]} | "
                  f"人员: {person_status} | "
                  f"准确率: {self._correct_decisions/self._step_count*100:.1f}%" if self._step_count > 0 else "")
    
    def get_accuracy(self) -> float:
        """获取当前准确率"""
        return self._correct_decisions / self._step_count if self._step_count > 0 else 0
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            'steps': self._step_count,
            'total_reward': self._total_reward,
            'correct_decisions': self._correct_decisions,
            'accuracy': self.get_accuracy()
        }


# 便捷函数：创建环境
def make_simple_ac_env(render_mode='human'):
    """创建智能空调环境"""
    return SimpleACEnv(render_mode=render_mode)


if __name__ == "__main__":
    # 简单测试
    env = SimpleACEnv()
    obs, info = env.reset()
    
    print("=== SimpleACEnv 测试 ===")
    print(f"观察空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    
    for episode in range(3):
        obs, info = env.reset()
        print(f"\nEpisode {episode + 1}")
        
        for step in range(10):
            action = env.action_space.sample()  # 随机动作
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            
            if terminated or truncated:
                break
    
    print("\n测试完成！")
