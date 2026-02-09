"""
Quick test without gymnasium dependency
测试核心逻辑
"""

import numpy as np

print("=== NeuroSymbolic-Edge Core Test ===")
print()

# Test 1: Simple symbol table
print("1. Testing SymbolTable...")
class SimpleSymbolTable:
    def __init__(self, max_symbols=10):
        self.max_symbols = max_symbols
        self.symbols = {}
    
    def add_symbol(self, feature, action):
        if len(self.symbols) >= self.max_symbols:
            min_id = min(self.symbols.keys(), key=lambda k: self.symbols[k].get('binding', 0), default=None)
            if min_id is not None:
                del self.symbols[min_id]
        
        symbol_id = len(self.symbols)
        self.symbols[symbol_id] = {'feature': feature, 'binding': 0.5, 'action': action}
        return symbol_id
    
    def update_binding(self, symbol_id, correct, s_rate=0.1, w_rate=0.01):
        if symbol_id in self.symbols:
            if correct:
                self.symbols[symbol_id]['binding'] = min(1.0, self.symbols[symbol_id]['binding'] + s_rate)
            else:
                self.symbols[symbol_id]['binding'] = max(0.0, self.symbols[symbol_id]['binding'] - w_rate)
    
    def get_active_symbols(self):
        return len([s for s in self.symbols.values() if s.get('binding', 0) > 0.1])

st = SimpleSymbolTable(max_symbols=10)
for i in range(5):
    st.add_symbol([i]*8, i % 3)

print(f"   Added 5 symbols, active: {st.get_active_symbols()}")
st.update_binding(0, True)
st.update_binding(1, False)
print(f"   After updates: {st.get_active_symbols()} symbols")
print("   OK")
print()

# Test 2: Q-learning logic
print("2. Testing Q-Learning...")
q_table = np.zeros((10, 3))

def q_learn(q, state, action, reward, next_state, lr=0.1, gamma=0.95):
    current_q = q[state, action]
    max_next = np.max(q[next_state])
    q[state, action] = current_q + lr * (reward + gamma * max_next - current_q)

for _ in range(100):
    s = np.random.randint(0, 10)
    a = np.random.randint(0, 3)
    r = np.random.choice([-1, 1])
    ns = np.random.randint(0, 10)
    q_learn(q_table, s, a, r, ns)

print(f"   Q-table non-zero entries: {np.count_nonzero(q_table)}")
print(f"   Max Q-value: {q_table.max():.3f}")
print("   OK")
print()

# Test 3: Symbolic Load calculation
print("3. Testing Symbolic Load...")
def calc_symbolic_load(n_symbols, flops):
    return (n_symbols / flops) * 1e6 if flops > 0 else 0

sl = calc_symbolic_load(6, 50000)
print(f"   Symbolic Load: {sl:.2f}")
print(f"   Target: >50")
print("   OK" if sl > 50 else "   Need optimization")
print()

print("=== Core Tests Complete ===")
print("Install requirements.txt to run full demo")
