"""
Clipping after optimization vs. constrained optimization, with TWO variables.

Cost: J = (x + y - 4)^2 + 0.1 * (x - y)^2      Limit: 0 <= x <= 1
x and y share the work of reaching x + y = 4, so when x is limited,
y can compensate. Clipping cannot do that. A constrained solve can.
"""
import casadi as ca
import numpy as np


def cost(x, y):
    return (x + y - 4) ** 2 + 0.1 * (x - y) ** 2


def solve(with_limit):
    opti = ca.Opti()
    x = opti.variable()
    y = opti.variable()
    opti.minimize(cost(x, y))
    if with_limit:
        opti.subject_to(opti.bounded(0, x, 1))   # the limit: 0 <= x <= 1
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes"})
    sol = opti.solve()
    return float(sol.value(x)), float(sol.value(y))


# CASE 1: unconstrained optimization (ignores the limit)
x1, y1 = solve(with_limit=False)

# CASE 2: clip x afterwards, leave y as it was
x2, y2 = float(np.clip(x1, 0, 1)), y1

# CASE 3: constrained optimization (the solver knows the limit)
x3, y3 = solve(with_limit=True)

print("\n========== OPTIMIZATION RESULTS ==========")
print("\n1. Unconstrained optimization")
print(f"x = {x1:.4f}   y = {y1:.4f}   cost = {cost(x1, y1):.4f}")
print("\n2. Clipping x after optimization")
print(f"x = {x2:.4f}   y = {y2:.4f}   cost = {cost(x2, y2):.4f}")
print("\n3. Constrained optimization")
print(f"x = {x3:.4f}   y = {y3:.4f}   cost = {cost(x3, y3):.4f}")
print("\n==========================================")
