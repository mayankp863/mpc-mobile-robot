"""
Stage 2: Model Predictive Control (MPC) for the mobile robot.

Same robot, same reference and same start as Stage 1 (we import them from
stage1_sim.py), but the controller is different. At every time step the MPC:
  1. looks at the robot's current state,
  2. plans the best v and w for the next N steps (respecting the limits),
  3. applies only the FIRST step of that plan,
  4. repeats from the new state.

Run (in the same folder as stage1_sim.py, with the virtual environment active):
    python stage2_mpc.py                    # figure-eight
    python stage2_mpc.py --shape circle
    python stage2_mpc.py --horizon 10       # try a shorter horizon
"""
import argparse
import time
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

# Everything shared with Stage 1 comes from that file, so the comparison is fair.
from stage1_sim import DT, T_END, V_MAX, W_MAX, make_reference, robot_step, simulate

# ------------------------------------------------------------ tuning knobs
N = 20                 # prediction horizon: how many steps MPC plans ahead
Q_POS = 10.0           # weight on position error (x and y)
Q_HEAD = 1.0           # weight on heading error
R_V, R_W = 0.1, 0.1    # weight on input size (v and w)
S_V, S_W = 0.5, 0.5    # weight on input change between steps (smoothness)


class MPC:
    """Builds the optimization problem once, then solves it every time step."""

    def __init__(self, horizon=N):
        self.N = horizon
        n = self.N
        opti = ca.Opti()

        # Unknowns the solver will find: states and inputs over the horizon.
        X = opti.variable(3, n + 1)     # columns: [x; y; theta] at steps 0..N
        U = opti.variable(2, n)         # columns: [v; w] at steps 0..N-1

        # Values we set before every solve (parameters).
        x0 = opti.parameter(3)          # the robot's current state
        Xref = opti.parameter(3, n + 1) # the next N+1 reference points
        u_prev = opti.parameter(2)      # the input we applied last step

        # Constraint 1: the plan starts at the measured state.
        opti.subject_to(X[:, 0] == x0)

        # Constraint 2: each state follows the robot model (same as robot_step).
        for k in range(n):
            xk, uk = X[:, k], U[:, k]
            x_next = xk + DT * ca.vertcat(uk[0] * ca.cos(xk[2]),
                                          uk[0] * ca.sin(xk[2]),
                                          uk[1])
            opti.subject_to(X[:, k + 1] == x_next)

        # Constraint 3: the motors have limits.
        opti.subject_to(opti.bounded(-V_MAX, U[0, :], V_MAX))
        opti.subject_to(opti.bounded(-W_MAX, U[1, :], W_MAX))

        # Cost: what "a good plan" means.
        cost = 0
        for k in range(1, n + 1):
            ex = X[0, k] - Xref[0, k]
            ey = X[1, k] - Xref[1, k]
            cost += Q_POS * (ex ** 2 + ey ** 2)
            # 1 - cos(angle error) is 0 when aligned and has no wrap-around problem
            cost += Q_HEAD * (1 - ca.cos(X[2, k] - Xref[2, k]))
        for k in range(n):
            cost += R_V * U[0, k] ** 2 + R_W * U[1, k] ** 2
            before = u_prev if k == 0 else U[:, k - 1]
            cost += S_V * (U[0, k] - before[0]) ** 2
            cost += S_W * (U[1, k] - before[1]) ** 2
        opti.minimize(cost)

        # Solver: IPOPT, set to silent.
        opti.solver("ipopt", {"print_time": False},
                    {"print_level": 0, "sb": "yes", "max_iter": 100})

        self.opti, self.X, self.U = opti, X, U
        self.x0, self.Xref, self.u_prev = x0, Xref, u_prev
        self.last = None        # previous solution, used as warm start
        self.failures = 0       # how many times the solver did not converge

    def control(self, state, xref_window, u_prev):
        """Return the first planned input (v, w) for the current state."""
        opti = self.opti
        opti.set_value(self.x0, state)
        opti.set_value(self.Xref, xref_window)
        opti.set_value(self.u_prev, u_prev)

        # Warm start: begin the search from last step's plan, shifted by one step.
        if self.last is None:
            opti.set_initial(self.X, xref_window)
            opti.set_initial(self.U, np.zeros((2, self.N)))
        else:
            Xs, Us = self.last
            opti.set_initial(self.X, np.hstack([Xs[:, 1:], Xs[:, -1:]]))
            opti.set_initial(self.U, np.hstack([Us[:, 1:], Us[:, -1:]]))

        try:
            sol = opti.solve()
            Xs, Us = sol.value(self.X), sol.value(self.U)
        except RuntimeError:            # solver gave up: use its last guess
            self.failures += 1
            Xs, Us = opti.debug.value(self.X), opti.debug.value(self.U)

        self.last = (Xs, Us)
        return Us[:, 0]


def simulate_mpc(shape, horizon=N):
    t = np.arange(0.0, T_END, DT)
    # The reference must extend N steps past the end so the last windows are full.
    t_ext = np.arange(0.0, T_END + (horizon + 2) * DT, DT)
    xr, yr, thr, _, _ = make_reference(shape, t_ext)

    state = np.array([xr[0] - 1.0, yr[0] - 1.0, thr[0] - 1.0])  # same start as Stage 1
    mpc = MPC(horizon)
    u_prev = np.zeros(2)
    log = {"x": [], "y": [], "v": [], "w": [], "err": [], "solve": []}

    for k in range(len(t)):
        window = np.vstack([xr[k:k + horizon + 1],
                            yr[k:k + horizon + 1],
                            thr[k:k + horizon + 1]])

        t0 = time.perf_counter()
        v, w = mpc.control(state, window, u_prev)
        log["solve"].append(time.perf_counter() - t0)

        log["x"].append(state[0]); log["y"].append(state[1])
        log["v"].append(v);        log["w"].append(w)
        log["err"].append(np.hypot(xr[k] - state[0], yr[k] - state[1]))

        state = robot_step(state, v, w)
        u_prev = np.array([v, w])

    return t, {k: np.array(val) for k, val in log.items()}, mpc.failures


def rmse_after(t, err, start=10.0):
    return np.sqrt(np.mean(err[t > start] ** 2))


def plot_comparison(t, ref_xy, base, mpc, shape, out):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    ax[0, 0].plot(*ref_xy, "--", color="gray", label="reference")
    ax[0, 0].plot(base["x"], base["y"], color="tab:orange", label="Stage 1 law")
    ax[0, 0].plot(mpc["x"], mpc["y"], color="tab:blue", label="MPC")
    ax[0, 0].plot(mpc["x"][0], mpc["y"][0], "o", color="tab:red", label="start")
    ax[0, 0].set_aspect("equal"); ax[0, 0].set_title("Path")
    ax[0, 0].set_xlabel("x [m]"); ax[0, 0].set_ylabel("y [m]"); ax[0, 0].legend()

    ax[0, 1].plot(t, base["err"], color="tab:orange", label="Stage 1 law")
    ax[0, 1].plot(t, mpc["err"], color="tab:blue", label="MPC")
    ax[0, 1].set_title("Position error"); ax[0, 1].set_xlabel("time [s]")
    ax[0, 1].set_ylabel("error [m]"); ax[0, 1].legend(); ax[0, 1].grid(alpha=0.3)

    for a, key, lim, name in [(ax[1, 0], "v", V_MAX, "speed v [m/s]"),
                              (ax[1, 1], "w", W_MAX, "turn rate w [rad/s]")]:
        a.plot(t, base[key], color="tab:orange", label="Stage 1 law")
        a.plot(t, mpc[key], color="tab:blue", label="MPC")
        a.axhline(lim, color="k", ls=":", lw=1); a.axhline(-lim, color="k", ls=":", lw=1)
        a.set_title(name + "  (dotted = limits)"); a.set_xlabel("time [s]")
        a.legend(); a.grid(alpha=0.3)

    fig.suptitle(f"Stage 2: MPC against the Stage 1 controller ({shape})")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=["eight", "circle"], default="eight")
    parser.add_argument("--horizon", type=int, default=N)
    args = parser.parse_args()

    t, ref_xy, base = simulate(args.shape)                 # Stage 1 controller
    t2, mpc, failures = simulate_mpc(args.shape, args.horizon)

    print(f"{'':16s}{'Stage 1 law':>12s}{'MPC':>10s}")
    print(f"{'max error [m]':16s}{base['err'].max():12.3f}{mpc['err'].max():10.3f}")
    print(f"{'RMSE >10 s [m]':16s}{rmse_after(t, base['err']):12.4f}{rmse_after(t, mpc['err']):10.4f}")
    print(f"{'max |v| [m/s]':16s}{np.abs(base['v']).max():12.3f}{np.abs(mpc['v']).max():10.3f}")
    print(f"{'max |w| [rad/s]':16s}{np.abs(base['w']).max():12.3f}{np.abs(mpc['w']).max():10.3f}")
    print(f"MPC solve time per step: mean {1000 * mpc['solve'].mean():.1f} ms, "
          f"max {1000 * mpc['solve'].max():.1f} ms (step length is {1000 * DT:.0f} ms)")
    print(f"slowest step:", mpc["solve"].argmax())
    print(f"solver failures: {failures}")

    out = f"stage2_{args.shape}.png"
    plot_comparison(t, ref_xy, base, mpc, args.shape, out)
    print(f"plot saved to: {out}")

