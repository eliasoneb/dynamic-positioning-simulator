import numpy as np

class ThrusterAllocator:
    def __init__(self):
        self.B = np.array([
            [1, 1, 0],
            [0, 0, 1],
            [-1.25, 1.25, 6.9]
        ])

    def allocate(self, Fx, Fy, Mz):
        tau = np.array([Fx, Fy, Mz])
        T = np.linalg.solve(self.B, tau)
        return T

    def compute_forces(self, T):


if __name__ == "__main__":
    allocator = ThrusterAllocator()

    print(allocator.allocate(10000, 0, 0))
    print(allocator.allocate(0, 0, -12500))
    print(allocator.allocate(0, 1000, 0))