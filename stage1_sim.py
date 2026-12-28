"""
Stage 1: Simulate a differential-drive robot and make it track a trajectory.

This is the BASELINE controller. In stage 2 you replace it with MPC and
compare the two using the same plots and the same error numbers.

Run:
    python stage1_sim.py                 # figure-eight trajectory
    python stage1_sim.py --shape circle  # circle trajectory
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

DT = 0.05          # simulation step [s]
T_END = 40.0       # simulation length [s]
V_MAX = 1.5        # speed limit [m/s]
W_MAX = 2.0        # turn-rate limit [rad/s]


# ---------------------------------------------------------------- reference
def make_reference(shape, t):
    """Return arrays x, y, theta, v, w of the trajectory we want to follow."""
    if shape == "circle":
        R, w0 = 3.0, 0.25
        x = R * np.cos(w0 * t) - R
        y = R * np.sin(w0 * t)
    else:  # figure-eight
        A, w0 = 3.0, 0.2
        x = A * np.sin(w0 * t)
        y = 0.5 * A * np.sin(2 * w0 * t)

    dx, dy = np.gradient(x, DT), np.gradient(y, DT)
    theta = np.unwrap(np.arctan2(dy, dx))   # direction of travel
    v = np.hypot(dx, dy)                    # speed along the path
    w = np.gradient(theta, DT)              # how fast the direction changes
    return x, y, theta, v, w


# -------------------------------------------------------------------- robot
def robot_step(state, v, w):
    """Unicycle model: state = [x, y, theta]. Inputs: speed v, turn rate w."""
    x, y, th = state
    return np.array([x + DT * v * np.cos(th),
                     y + DT * v * np.sin(th),
                     th + DT * w])


# --------------------------------------------------------------- controller
def tracking_controller(state, ref, gains=(1.5, 4.0, 2.5)):
    """
    Kanayama tracking law (a classic nonlinear controller).
    1. Compute the error between robot and reference, expressed in the
       robot's own frame (ahead / sideways / heading).
    2. Command a speed and turn rate that push those errors to zero.
    """
    kx, ky, kth = gains
    x, y, th = state
    xr, yr, thr, vr, wr = ref

    # world-frame error -> robot-frame error
    ex = np.cos(th) * (xr - x) + np.sin(th) * (yr - y)
    ey = -np.sin(th) * (xr - x) + np.cos(th) * (yr - y)
    eth = np.arctan2(np.sin(thr - th), np.cos(thr - th))  # wrap to [-pi, pi]

    v = vr * np.cos(eth) + kx * ex
    w = wr + vr * (ky * ey + kth * np.sin(eth))
    return np.clip(v, -V_MAX, V_MAX), np.clip(w, -W_MAX, W_MAX)


# ---------------------------------------------------------------------- run
def simulate(shape):
    t = np.arange(0.0, T_END, DT)
    xr, yr, thr, vr, wr = make_reference(shape, t)

    state = np.array([xr[0] - 1.0, yr[0] - 1.0, thr[0] - 1.0])  # start off-track
    log = {"x": [], "y": [], "v": [], "w": [], "err": []}

    for k in range(len(t)):
        ref = (xr[k], yr[k], thr[k], vr[k], wr[k])
        v, w = tracking_controller(state, ref)
        log["x"].append(state[0]); log["y"].append(state[1])
        log["v"].append(v);        log["w"].append(w)
        log["err"].append(np.hypot(xr[k] - state[0], yr[k] - state[1]))
        state = robot_step(state, v, w)

    return t, (xr, yr), {k: np.array(val) for k, val in log.items()}


def plot_results(t, ref_xy, log, shape, out):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    ax[0].plot(*ref_xy, "--", color="gray", label="reference")
    ax[0].plot(log["x"], log["y"], color="tab:blue", label="robot")
    ax[0].plot(log["x"][0], log["y"][0], "o", color="tab:red", label="start")
    ax[0].set_aspect("equal"); ax[0].set_title("Path")
    ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]"); ax[0].legend()

    ax[1].plot(t, log["err"], color="tab:red")
    ax[1].set_title("Position error"); ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("error [m]"); ax[1].grid(alpha=0.3)

    ax[2].plot(t, log["v"], label="v [m/s]")
    ax[2].plot(t, log["w"], label="w [rad/s]")
    ax[2].set_title("Controller outputs"); ax[2].set_xlabel("time [s]")
    ax[2].legend(); ax[2].grid(alpha=0.3)

    fig.suptitle(f"Stage 1: baseline tracking controller ({shape})")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=["eight", "circle"], default="eight")
    args = parser.parse_args()

    t, ref_xy, log = simulate(args.shape)
    settled = t > 10.0  # ignore the start-up transient
    print(f"max error      : {log['err'].max():.3f} m")
    print(f"RMSE after 10 s: {np.sqrt(np.mean(log['err'][settled] ** 2)):.4f} m")

    out = f"stage1_{args.shape}.png"
    plot_results(t, ref_xy, log, args.shape, out)
    print(f"plot saved to  : {out}")
