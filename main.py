from vessel import Vessel
from controller import PController
import matplotlib.pyplot as plt

ship = Vessel(
    mass=100000,
    inertia=4000000,
    d_u=5000,
    d_v=10000,
    d_r=500000
)

dt = 0.1
posisjon = []
tid = []

controller = PController(K_p=1000)
x_ref = 10

for i in range(1000):
    F_x = controller.compute(x_ref, ship.x)
    ship.update(F_x, 0, 0, dt)
    posisjon.append(ship.x)
    tid.append((i+1)*dt)
plt.ylabel("Surge position [m]")
plt.title("Position Control with P Controller")
plt.plot(tid, posisjon)
plt.xlabel("Time [s]")
plt.grid()
plt.axhline(y=x_ref, color="red", linestyle="--")
plt.show()