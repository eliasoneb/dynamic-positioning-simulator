import control as ct
import matplotlib.pyplot as plt

mass = 100000
d_u = 5000
K_p = 848
K_d = 5639.2

G = ct.tf([1], [mass, d_u, 0])
K = ct.tf( [K_d, K_p], [0,0,1] )

L = K * G

ct.bode_plot(L, dB=True, display_margins=True)
plt.show()