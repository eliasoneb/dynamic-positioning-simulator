from vessel import Vessel
import matplotlib.pyplot as plt

ship = Vessel(
    mass=100000,
    inertia=4000000,
    d_u=5000,
    d_v=10000,
    d_r=500000
)

dt = 0.1
hastighet = []
tid = []

for i in range(1000):
    ship.update(10000, 0, 0, dt)
    hastighet.append(ship.u)
    tid.append((i+1)*dt)
plt.xlabel("Time [s]")
plt.ylabel("Surge velocity [m/s]")
plt.title("Vessel Surge Step Response")
plt.grid()
plt.plot(tid, hastighet)
plt.show()