import control as ct
import matplotlib.pyplot as plt

mass = 100000
d_u = 5000
w_c = 0.094
T_i = 10/w_c
K_p = 848
K_d = 5639.2
K_i = K_p/(T_i)

G = ct.tf([1], [mass, d_u, 0])
K = ct.tf( [K_d, K_p, K_i], [0,1,0] )

L = K * G

ct.bode_plot(L, dB=True, display_margins=True)
plt.show()