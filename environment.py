"""Disturbances acting on the vessel. All directions are where the force pushes TOWARDS
[rad], in the same fixed frame as x and y."""
import numpy as np

G = 9.81


class Wind:
    """Constant force that switches on at a given time."""

    def __init__(self, force, direction, start=0, lever=2.0):
        self.force = force
        self.direction = direction
        self.start = start
        self.lever = lever  # [m] simplified: gives a moment when the wind is not along the hull

    def load(self, t, x, y, psi):
        F = self.force if t >= self.start else 0
        Mz = F * self.lever * np.sin(self.direction - psi)
        return F * np.cos(self.direction), F * np.sin(self.direction), Mz


class Waves:
    """Sum of regular deep-water waves: an oscillating force plus a constant drift force."""

    def __init__(self, components, direction, drift_force, mass, lever=1.0):
        self.a = np.array([c[0] for c in components])       # amplitude [m]
        self.w = 2 * np.pi / np.array([c[1] for c in components])  # from period [s]
        self.k = self.w**2 / G                              # wave number [1/m]
        # Each component travels in a slightly different direction
        self.beta = direction + np.array([c[2] for c in components])
        self.direction = direction
        self.drift_force = drift_force
        self.mass = mass
        self.lever = lever

    def phase(self, t, x, y):
        x, y = np.asarray(x)[..., None], np.asarray(y)[..., None]
        return self.k * (x * np.cos(self.beta) + y * np.sin(self.beta)) - self.w * t

    def elevation(self, t, x, y):
        """Height of the water surface."""
        return (self.a * np.cos(self.phase(t, x, y))).sum(axis=-1)

    def load(self, t, x, y, psi):
        # Simplified: half the mass times the water acceleration at the surface
        F = 0.5 * self.mass * self.a * self.w**2 * np.sin(self.phase(t, x, y))
        Fx = (F * np.cos(self.beta)).sum() + self.drift_force * np.cos(self.direction)
        Fy = (F * np.sin(self.beta)).sum() + self.drift_force * np.sin(self.direction)
        Mz = self.lever * (Fy * np.cos(psi) - Fx * np.sin(psi))
        return Fx, Fy, Mz
