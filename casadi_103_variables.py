"""One complete NMPC optimization, using 103 scalar decision variables."""
import numpy as np
import casadi as ca

# 1. Configuration
DT = 0.05
N = 20
V_MAX, W_MAX = 1.5, 2.0
Q_POS, Q_HEAD = 10.0, 1.0
R_V, R_W = 0.1, 0.1
S_V, S_W = 0.5, 0.5

# 2. Known reference: circle, one second into the future
t = np.arange(N + 1) * DT
R, w0 = 3.0, 0.25
reference = np.vstack([
    R * np.cos(w0 * t) - R,
    R * np.sin(w0 * t),
    np.pi / 2 + w0 * t,
])
state = reference[:, 0] - np.array([1., 1., 1.])
previous_input = np.zeros(2)

# 3. Construct the optimization problem
opti = ca.Opti()
X = opti.variable(3, N + 1)  # 63 scalar state variables
U = opti.variable(2, N)      # 40 scalar input variables

x0 = opti.parameter(3)
Xref = opti.parameter(3, N + 1)
u_prev = opti.parameter(2)

# 4. Initial state and model equality constraints
opti.subject_to(X[:, 0] == x0)

for k in range(N):
    xk = X[:, k]
    uk = U[:, k]
    f = ca.vertcat(
        uk[0] * ca.cos(xk[2]),
        uk[0] * ca.sin(xk[2]),
        uk[1],
    )
    opti.subject_to(X[:, k + 1] == xk + DT * f)

# 5. Input inequality constraints
opti.subject_to(opti.bounded(-V_MAX, U[0, :], V_MAX))
opti.subject_to(opti.bounded(-W_MAX, U[1, :], W_MAX))

# 6. Objective function
J_pos = 0
J_head = 0
J_input = 0
J_smooth = 0

for k in range(1, N + 1):
    ex = X[0, k] - Xref[0, k]
    ey = X[1, k] - Xref[1, k]
    eth = X[2, k] - Xref[2, k]
    J_pos += Q_POS * (ex**2 + ey**2)
    J_head += Q_HEAD * (1 - ca.cos(eth))

for k in range(N):
    J_input += R_V * U[0, k]**2 + R_W * U[1, k]**2
    before = u_prev if k == 0 else U[:, k - 1]
    J_smooth += S_V * (U[0, k] - before[0])**2
    J_smooth += S_W * (U[1, k] - before[1])**2

J = J_pos + J_head + J_input + J_smooth
opti.minimize(J)

# 7. Supply known parameters and initial guesses
opti.set_value(x0, state)
opti.set_value(Xref, reference)
opti.set_value(u_prev, previous_input)
opti.set_initial(X, reference)
opti.set_initial(U, np.zeros((2, N)))

# 8. Configure IPOPT and solve once
opti.solver("ipopt", {"print_time": False},
            {"print_level": 0, "sb": "yes", "max_iter": 100})
sol = opti.solve()

# 9. Extract the complete optimization solution
X_opt = sol.value(X)
U_opt = sol.value(U)

print("State decision variables:", X_opt.size)
print("Input decision variables:", U_opt.size)
print("Total decision variables:", X_opt.size + U_opt.size)
print("Solver status:", opti.stats()["return_status"])
print("\nPredicted states [x, y, theta]:")
print("step     time       x        y      theta")
for k in range(N + 1):
    print(f"{k:4d}  {k*DT:7.2f}  {X_opt[0,k]:8.4f}  "
          f"{X_opt[1,k]:8.4f}  {X_opt[2,k]:8.4f}")
print("\nOptimized controls [v, omega]:")
print("step       v      omega")
for k in range(N):
    print(f"{k:4d}  {U_opt[0,k]:8.4f}  {U_opt[1,k]:8.4f}")

print("\nCost breakdown:")
for name, expr in [("Position", J_pos), ("Heading", J_head),
                   ("Input", J_input), ("Smoothness", J_smooth),
                   ("Total", J)]:
    print(f"{name:12s}: {sol.value(expr):.6f}")

print("\nFirst control vector to apply:", U_opt[:, 0])

# Verify the returned plan within numerical tolerance.
pred = X_opt[:, :-1] + DT * np.vstack([
    U_opt[0] * np.cos(X_opt[2, :-1]),
    U_opt[0] * np.sin(X_opt[2, :-1]),
    U_opt[1],
])
residual = np.max(np.abs(X_opt[:, 1:] - pred))
assert np.max(np.abs(X_opt[:, 0] - state)) < 1e-6
assert residual < 1e-6
assert np.max(np.abs(U_opt[0])) <= V_MAX + 1e-6
assert np.max(np.abs(U_opt[1])) <= W_MAX + 1e-6
print("Maximum model constraint residual:", residual)
print("Plan checks: PASS")
