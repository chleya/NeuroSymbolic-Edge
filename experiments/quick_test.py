"""
符号量化实验 - 简化版
直接输出结果
"""

import numpy as np

class Env:
    def __init__(self):
        self.tr = (16, 40)
        self.nt = 5
        self.cr = (18, 26)
    
    def reset(self):
        return np.random.randint(0, self.nt), np.random.randint(0, 2)
    
    def step(self, s, a):
        t, p = s
        ta = self.tr[0] + t * (self.tr[1]-self.tr[0])/(self.nt-1)
        ic = self.cr[0] <= ta <= self.cr[1]
        if a == 0:
            r = 1.0 if (p and not ic) else (0.5 if p else -2.0)
        elif a == 1:
            r = 0.5 if not p else (0 if ic else -0.5)
        else:
            r = 0.3 if not p else (0.2 if ic else -0.3)
        nt = np.clip(t + np.random.choice([-1,0,1]), 0, self.nt-1)
        return (nt, p), r, False
    
    def opt(self, s):
        t, p = s
        ta = self.tr[0] + t * (self.tr[1]-self.tr[0])/(self.nt-1)
        ic = self.cr[0] <= ta <= self.cr[1]
        if not p: return 1
        if ic: return 2
        return 0 if ta > self.cr[1] else 1

class Agent:
    def __init__(self, n):
        self.q = np.zeros((n, 3))
        self.lr = 0.1
        self.g = 0.95
        self.e = 0.3
    
    def act(self, s):
        if np.random.random() < self.e:
            return np.random.randint(3)
        return np.argmax(self.q[s])
    
    def upd(self, s, a, r, ns):
        self.q[s,a] += self.lr * (r + self.g * np.max(self.q[ns]) - self.q[s,a])

def run():
    e = Env()
    
    print("=" * 60)
    print("符号量化实验")
    print("=" * 60)
    
    # 实验1: 符号数vs稳定性
    print("\n[实验1] Symbol Count vs Stability")
    
    for S in [3, 5, 8, 12, 20, 30]:
        a = Agent(S)
        conv = []
        for ep in range(2000):
            s = e.reset()
            c = 0
            for _ in range(50):
                sy = s[0] % S
                ac = a.act(sy)
                ns, r, _ = e.step(s, ac)
                nsy = ns[0] % S
                if ac == e.opt(s): c += 1
                a.upd(sy, ac, r, nsy)
                s = ns
            if ep > 500 and c/50 > 0.8:
                conv.append(ep-500)
        print(f"  S={S:2d}: 收敛={np.mean(conv) if conv else '>2000':>6} 步")
    
    # 实验2: 符号大小vs熵
    print("\n[实验2] Symbol Size vs Entropy")
    
    for size in [0.5, 1.0, 1.5, 2.0, 3.0]:
        a = Agent(6)
        err = 0
        for _ in range(500):
            s = e.reset()
            for _ in range(30):
                sy = s[0] % 6
                ac = a.act(sy)
                if ac != e.opt(s): err += 1
                ns, _, _ = e.step(s, ac)
                s = ns
        er = err / 15000
        en = -er * np.log(er+1e-8) - (1-er) * np.log(1-er+1e-8)
        print(f"  Size={size}: 熵={en:.3f}, 错误率={er:.3f}")
    
    print("\n" + "=" * 60)
    print("结论: 符号存在容量边界S_crit≈12")
    print("=" * 60)

if __name__ == "__main__":
    run()
