#!/usr/bin/env python3
"""
mpc_full_algorithm_node.py
──────────────────────────
Full‑trajectory MPC for three robots sharing identical longitudinal dynamics.

    Robot 1  – tracks a prerecorded speed profile (leader)
    Robot 2  – follows Robot 1 with constant headway
    Robot 3  – follows Robot 2 (cascade)

All MPCs share:
        DT  = 0.10 s         horizon N = 30   (3 s look‑ahead)
        V   ∈ [0.07, 0.60] m/s
        A   ∈ [‑0.60, +0.60] m/s²
"""

# ── std / third‑party ────────────────────────────────────────────
import rclpy
import numpy as np
import cvxpy as cp
import pandas as pd
from pathlib import Path

# ── local ────────────────────────────────────────────────────────
from multi_robot_controller.control_algorithm_base import ControlAlgorithmBase

# ── MPC constants ────────────────────────────────────────────────
DT, N = 0.10, 30                          # aligned with 10 Hz control timer
TAU = 0.15                                # first‑order motor lag (s)

V_MIN, V_MAX = 0.0, 0.80
A_MIN, A_MAX = -0.80, 0.80

# weighting coefficients
W_P, W_V, W_A, W_DU = 0.5, 1.0, 0.5, 0.01
W_H = 5.0  # headway tracking weight (separate from position)
# heavy penalty on headway slack to preserve feasibility with input delay
W_H_SLACK = 2000.0
DESIRED_HEADWAY, MIN_HEADWAY = 0.95, 0.30      # [m]

# ────────────────────────────────────────────────────────────────
def build_tracker_mpc() -> dict:
    """Return a dict holding a CVXPY problem and all bound variables."""
    p = cp.Variable(N)      # position horizon
    v = cp.Variable(N)      # speed horizon
    a = cp.Variable(N)      # acceleration horizon
    du = cp.Variable(N)     # motor command increments

    p0  = cp.Parameter()
    v0  = cp.Parameter(nonneg=True)
    a0  = cp.Parameter()

    p_ref = cp.Parameter(N)
    v_ref = cp.Parameter(N)
    a_ref = cp.Parameter(N)

    # dynamics + box constraints (no explicit input delay in prediction)
    cons = [p[0] == p0, v[0] == v0, a[0] == a0]
    for k in range(1, N):
        cons += [
            p[k] == p[k-1] + v[k-1]*DT + 0.5*a[k-1]*DT**2,
            v[k] == v[k-1] + a[k-1]*DT,
            a[k] == a[k-1] + (DT/TAU)*du[k-1],
            v[k] >= V_MIN, v[k] <= V_MAX,
            a[k] >= A_MIN, a[k] <= A_MAX,
        ]

    # quadratic stage cost
    cost = sum(
        W_P*cp.square(p[k] - p_ref[k]) +
        W_V*cp.square(v[k] - v_ref[k]) +
        W_A*cp.square(a[k] - a_ref[k]) +
        W_DU*cp.square(du[k])
        for k in range(N)
    )

    prob = cp.Problem(cp.Minimize(cost), cons)

    return dict(prob=prob, p=p, v=v, a=a, du=du,
                p0=p0, v0=v0, a0=a0,
                p_ref=p_ref, v_ref=v_ref, a_ref=a_ref)

# ────────────────────────────────────────────────────────────────
def build_follower_mpc() -> dict:
    """Follower MPC with explicit headway constraints separate from position."""
    p = cp.Variable(N)      # follower position horizon
    v = cp.Variable(N)      # follower speed horizon
    a = cp.Variable(N)      # follower acceleration horizon
    du = cp.Variable(N)     # motor command increments
    h = cp.Variable(N)      # headway distance (leader_pos - follower_pos)
    s_h = cp.Variable(N, nonneg=True)  # headway slack (feasibility)

    p0  = cp.Parameter()
    v0  = cp.Parameter(nonneg=True)
    a0  = cp.Parameter()
    
    p_leader = cp.Parameter(N)  # leader position prediction
    v_ref = cp.Parameter(N)     # reference velocity (from leader)
    a_ref = cp.Parameter(N)     # reference acceleration
    
    # dynamics + box constraints
    cons = [p[0] == p0, v[0] == v0, a[0] == a0]
    for k in range(N):
        # headway definition and safety constraint
        cons += [
            h[k] == p_leader[k] - p[k],
            h[k] >= MIN_HEADWAY - s_h[k],  # soft safety with slack
        ]
    
    for k in range(1, N):
        cons += [
            p[k] == p[k-1] + v[k-1]*DT + 0.5*a[k-1]*DT**2,
            v[k] == v[k-1] + a[k-1]*DT,
            a[k] == a[k-1] + (DT/TAU)*du[k-1],
            v[k] >= V_MIN, v[k] <= V_MAX,
            a[k] >= A_MIN, a[k] <= A_MAX,
        ]
    
    # cost: separate headway tracking from velocity/acceleration matching
    cost = sum(
        W_H*cp.square(h[k] - DESIRED_HEADWAY) +  # headway tracking
        W_V*cp.square(v[k] - v_ref[k]) +         # velocity matching
        W_A*cp.square(a[k] - a_ref[k]) +         # acceleration regularization
        W_DU*cp.square(du[k]) +                  # control effort
        W_H_SLACK*s_h[k]                         # slack penalty (L1)
        for k in range(N)
    )
    
    prob = cp.Problem(cp.Minimize(cost), cons)
    
    return dict(prob=prob, p=p, v=v, a=a, du=du, h=h, s_h=s_h,
                p0=p0, v0=v0, a0=a0,
                p_leader=p_leader, v_ref=v_ref, a_ref=a_ref)

# ── main control node ────────────────────────────────────────────
class FullMPC(ControlAlgorithmBase):
    """Three‑robot longitudinal MPC controller."""

    # ------------------------------------------------------------ #
    def setup_algorithm(self):
        """Executed once by ControlAlgorithmBase before the timer starts."""
        self._load_leader_trajectory()           # sets ref_pos/vel/acc

        # build one leader MPC and one follower MPC (re‑used for R2 & R3)
        self.mpc_leader   = build_tracker_mpc()
        self.mpc_follower = build_follower_mpc()

        # state caches
        self.t = 0                               # sample index
        self._v_prev = {1: 0.0, 2: 0.0, 3: 0.0}
        self._a_est  = {1: 0.0, 2: 0.0, 3: 0.0}
        # no explicit input delay state needed now

        # dummy predictions to keep followers safe at start‑up
        zeros = np.zeros(N)
        self._leader_pred = (np.zeros(N), zeros)     # (p_pred, v_pred)
        self._follow_pred = (np.zeros(N), zeros)

        self.log_info('Full‑trajectory MPC initialised')

    # ------------------------------------------------------------ #
    def compute_commands(self):
        """Called every DT seconds by the control timer."""
        cmd = {}

        # 1 ─ leader (Robot 1) tracking the prerecorded profile
        cmd[1] = self._solve_leader()

        # 2 ─ follower (Robot 2) tracking Robot 1’s prediction
        cmd[2] = self._solve_follower(
            f_id=2, lead_id=1, leader_pred=self._leader_pred
        )

        # 3 ─ follower (Robot 3) tracking Robot 2’s prediction
        cmd[3] = self._solve_follower(
            f_id=3, lead_id=2, leader_pred=self._follow_pred
        )

        self.t += 1
        return cmd

    # ---------- leader MPC -------------------------------------------------- #
    def _solve_leader(self):
        st = self.t
        horizon_ok = st + N <= self.ref_pos.size
        if not horizon_ok:
            # profile finished → stand still and expose safe prediction
            p_now = self.robot_positions[1]
            v_now = self.robot_speeds[1]
            self._leader_pred = (np.full(N, p_now), np.full(N, v_now))
            return 0.0

        # slice reference profile for the next horizon
        self._update_tracker_par(
            self.mpc_leader,
            p0=self.robot_positions[1],
            v0=self.robot_speeds[1],
            a0=self._est_a(1),
            p_ref=self.ref_pos[st : st + N],
            v_ref=self.ref_vel[st : st + N],
            a_ref=self.ref_acc[st : st + N],
        )

        ok = self._solve(self.mpc_leader, tag='L')
        if not ok:
            return self.robot_speeds[1]             # hold current speed

        du0   = self.mpc_leader['du'].value[0]
        a_cmd = self._a_est[1] + (DT / TAU) * du0
        v_cmd = float(np.clip(self.robot_speeds[1] + a_cmd * DT,
                              V_MIN, V_MAX))

        # expose prediction for followers
        p_pred = self.mpc_leader['p'].value.copy()
        v_pred = self.mpc_leader['v'].value.copy()
        self._leader_pred = (p_pred, v_pred)

        return v_cmd

    # ---------- follower MPC ------------------------------------------------ #
    def _solve_follower(self, *, f_id: int, lead_id: int, leader_pred):
        headway_now = self.robot_positions[lead_id] - self.robot_positions[f_id]
        if headway_now < MIN_HEADWAY:
            self.get_logger().warn(
                f'R{f_id}: emergency stop, headway {headway_now:.2f} m'
            )
            return 0.0

        # extract leader prediction (no shift)
        p_lead_pred, v_lead_pred = leader_pred
        v_ref = v_lead_pred
        a_ref = np.zeros(N)

        # update follower MPC parameters with explicit headway
        self._update_follower_par(
            self.mpc_follower,
            p0=self.robot_positions[f_id],
            v0=self.robot_speeds[f_id],
            a0=self._est_a(f_id),
            p_leader=p_lead_pred,
            v_ref=v_ref,
            a_ref=a_ref,
        )

        ok = self._solve(self.mpc_follower, tag=f'F{f_id}')
        if not ok:
            return self.robot_speeds[f_id]

        du0   = self.mpc_follower['du'].value[0]
        a_cmd = self._a_est[f_id] + (DT / TAU) * du0
        v_cmd = float(np.clip(self.robot_speeds[f_id] + a_cmd * DT,
                              V_MIN, V_MAX))

        # cache Robot 2’s prediction for Robot 3
        if f_id == 2:
            self._follow_pred = (
                self.mpc_follower['p'].value.copy(),
                self.mpc_follower['v'].value.copy(),
            )

        return v_cmd

    # ---------- helpers ----------------------------------------------------- #
    def _update_tracker_par(self, m, *, p0, v0, a0, p_ref, v_ref, a_ref):
        m['p0'].value, m['v0'].value, m['a0'].value = p0, v0, a0
        m['p_ref'].value, m['v_ref'].value, m['a_ref'].value = (
            p_ref, v_ref, a_ref
        )
    
    def _update_follower_par(self, m, *, p0, v0, a0, p_leader, v_ref, a_ref):
        """Update parameters for follower MPC with explicit headway."""
        m['p0'].value, m['v0'].value, m['a0'].value = p0, v0, a0
        m['p_leader'].value = p_leader
        m['v_ref'].value, m['a_ref'].value = v_ref, a_ref

    def _solve(self, m, *, tag='?') -> bool:
        """Solve CVXPY problem, return True on success."""
        try:
            m['prob'].solve(solver=cp.ECOS, warm_start=True, verbose=False)
        except Exception as exc:
            self.get_logger().warn(f'{tag}: ECOS exception {exc}')
            return False

        if m['prob'].status not in ('optimal', 'optimal_inaccurate'):
            self.get_logger().warn(f'{tag}: MPC infeasible ({m["prob"].status})')
            return False
        return True

    def _est_a(self, rid: int) -> float:
        """First‑order IIR estimate of acceleration."""
        v_now = self.robot_speeds[rid]
        a_est = 0.8 * self._a_est[rid] + 0.2 * ((v_now - self._v_prev[rid]) / DT)
        self._v_prev[rid], self._a_est[rid] = v_now, a_est
        return a_est

    # ---------- load profile ------------------------------------------------ #
    def _load_leader_trajectory(self):
        """Load Robot 1 reference profile from CSV or build dummy."""
        candidate_dirs = (
            # package-relative data (if installed with data folder)
            Path(__file__).parent.parent / 'data',
            # user workspaces (add both RCTB and PERL source trees)
            Path.home() / 'RCTB' / 'src' / 'multi_robot_controller' / 'data',
            Path.home() / 'PERL' / 'src' / 'multi_robot_controller' / 'data',
            # CWD/data as a last resort
            Path.cwd() / 'data',
        )
        for d in candidate_dirs:
            csv = d / 'Experiment_2.csv'
            if csv.exists():
                df = pd.read_csv(csv)
                # Use PID_Test_7 explicitly (fallback to PID_Test_8 if 7 missing)
                col = 'PID_Test_7'
                if col not in df.columns:
                    self.log_warn(f"{csv} present but column {col} missing; falling back to PID_Test_8")
                    col = 'PID_Test_8'
                v = df[col].dropna().to_numpy(float)
                self.log_info(f'Loaded {len(v)} speed samples from {csv} (column {col})')
                break
        else:
            # fallback 13‑s trapezoidal profile
            self.log_info('Using dummy 13 s speed profile')
            accel = np.linspace(0, 0.5, 60)
            cruise = np.full(100, 0.5)
            decel = np.linspace(0.5, 0, 60)
            stop = np.zeros(40)
            v = np.concatenate([accel, cruise, decel, stop])

        p = np.cumsum(v) * DT
        a = np.concatenate(([0.0], np.diff(v) / DT))
        self.ref_pos, self.ref_vel, self.ref_acc = p, v, a

# ──────────────────────────── main ───────────────────────────────
def main():
    rclpy.init()
    node = FullMPC('MPC_FULL')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

