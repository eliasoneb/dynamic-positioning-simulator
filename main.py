from vessel import Vessel
from controller import PController, PDController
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

controller = PDController(K_p=848, K_d = 5639.2)
x_ref = 10
F_w = 0

for i in range(2000):
    if (i)*dt >= 100:
        F_w = 2000
    F_x = controller.compute(x_ref, ship.x, ship.u) + F_w
    ship.update(F_x, 0, 0, dt)
    posisjon.append(ship.x)
    tid.append((i+1)*dt)
    
plt.ylabel("Surge position [m]")
plt.title("Position Control with PD Controller")
plt.plot(tid, posisjon)
plt.xlabel("Time [s]")
plt.axvline(x=100, color="green", linestyle="--", label="Wind disturbance")
plt.legend()
plt.grid()
plt.axhline(y=x_ref, color="red", linestyle="--")
plt.show()