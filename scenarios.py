"""Scenarios for the DP system, simulated with and without the regulator.

    python scenarios.py      plots position and heading error for every scenario
"""
from dataclasses import dataclass

import numpy as np

from controller import PIDController
from environment import Waves, Wind
from vessel import Vessel

DT = 0.1
MASS, INERTIA = 100000, 4000000
D_U, D_V, D_R = 5000, 10000, 500000
W_C = 0.094
DEG = np.pi / 180


def tune(m, d, w_c=W_C, phase_margin=60 * DEG):
    """Same recipe as frequency_analysis.py: PD gives the phase margin, then T_i = 10/w_c."""
    lead = phase_margin - np.pi / 2 + np.arctan(m * w_c / d)
    K_p = w_c * np.hypot(m * w_c, d) * np.cos(lead)
    K_d = K_p * np.tan(lead) / w_c
    return dict(K_p=K_p, K_i=K_p * w_c / 10, K_d=K_d)


SURGE = dict(K_p=848, K_i=848 * W_C / 10, K_d=5639.2)  # from main.py
SWAY = tune(MASS, D_V)
YAW = tune(INERTIA, D_R)


@dataclass
class Scenario:
    name: str
    title: str
    t_end: float
    speedup: float     # simulated seconds per second of video
    references: list   # (from time, x, y, heading)
    wind: Wind = None
    waves: Waves = None

    def reference(self, t):
        return [r[1:] for r in self.references if t >= r[0]][-1]


def sea(direction, scale=1.0):
    """Components: (amplitude [m], period [s], direction offset [rad])."""
    return Waves([(0.30 * scale, 7.5, 0), (0.20 * scale, 5.7, 0.35), (0.10 * scale, 4.3, -0.4)],
                 direction, drift_force=1000 * scale, mass=MASS)


SCENARIOS = [
    Scenario("1 Ideal", "Ideal: move 10 m, no disturbances", 300, 10,
             [(0, 10, 0, 0)]),
    Scenario("2 Wind", "Wind: 2000 N from t = 100 s", 500, 10,
             [(0, 10, 0, 0)], wind=Wind(2000, 0, start=100)),
    Scenario("3 Waves", "Waves: hold position", 240, 4,
             [(0, 0, 0, 0)], waves=sea(145 * DEG, 1.2)),
    Scenario("4 Turning", "Turning: 90 deg, sideways and back", 460, 10,
             [(0, 0, 0, 0), (10, 0, 0, 90 * DEG), (160, 10, 0, 90 * DEG), (310, 10, 0, 0)]),
    Scenario("5 Storm", "Storm: wind, waves and a 45 deg turn", 300, 5,
             [(0, 0, 0, 0), (150, 0, 0, 45 * DEG)],
             wind=Wind(3000, 60 * DEG, start=20), waves=sea(75 * DEG, 1.8)),
]


def simulate(sc, regulator=True):
    """Return arrays t, pose (x, y, psi), ref (x, y, psi) and force (Fx, Fy, Mz).

    Positions and regulator forces are in the fixed frame. The position regulators work in the
    fixed frame, so the integrators keep pointing the right way when the ship turns.
    """
    ship = Vessel(MASS, INERTIA, D_U, D_V, D_R)
    pid_x, pid_y, pid_psi = (PIDController(**k) for k in (SURGE, SWAY, YAW))
    n = round(sc.t_end / DT)
    t = np.arange(n + 1) * DT
    pose, ref, force = np.zeros((n + 1, 3)), np.zeros((n + 1, 3)), np.zeros((n + 1, 3))
    for i in range(n + 1):
        ref[i] = sc.reference(t[i])
        pose[i] = ship.x, ship.y, ship.psi
        c, s = np.cos(ship.psi), np.sin(ship.psi)
        if regulator:
            force[i] = (
                pid_x.compute(ref[i, 0], ship.x, ship.u * c - ship.v * s, DT),
                pid_y.compute(ref[i, 1], ship.y, ship.u * s + ship.v * c, DT),
                pid_psi.compute(ref[i, 2], ship.psi, ship.r, DT))
        total = force[i].copy()
        for disturbance in (sc.wind, sc.waves):
            if disturbance:
                total += disturbance.load(t[i], ship.x, ship.y, ship.psi)
        Fx, Fy, Mz = total
        ship.update(Fx * c + Fy * s, -Fx * s + Fy * c, Mz, DT)
    return t, pose, ref, force


def errors(pose, ref):
    """Distance from the reference [m] and heading error [deg]."""
    e = pose - ref
    return np.hypot(e[:, 0], e[:, 1]), np.abs(e[:, 2]) / DEG


def plot():
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(SCENARIOS), 2, figsize=(12, 13), layout="constrained")
    for sc, row in zip(SCENARIOS, axes):
        for on, color, text in ((False, "tab:red", "without regulator"), (True, "tab:blue", "with PID")):
            t, pose, ref, _ = simulate(sc, on)
            for ax, e in zip(row, errors(pose, ref)):
                ax.plot(t, e, color=color, label=text)
        for ax, unit, low in zip(row, ("Position error [m]", "Heading error [deg]"), (15, 10)):
            ax.set_ylabel(unit)
            ax.set_ylim(0, max(low, 1.1 * max(ax.lines[1].get_ydata())))
            ax.grid()
        row[0].set_title(sc.title, loc="left")
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    plt.show()


if __name__ == "__main__":
    plot()
