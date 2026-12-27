import numpy as np

class Vessel:
    def __init__(self, mass, inertia, d_u, d_v, d_r):
        self.mass = mass
        self.inertia =inertia
        self.x = 0
        self.y = 0
        self.psi = 0
        self.u = 0 
        self.v = 0
        self.r = 0
        self.d_u = d_u
        self.d_v = d_v
        self.d_r = d_r
        

    def acceleration(self, Fx, Fy, Mz):
        u_dot = (Fx-self.d_u*self.u)/self.mass
        v_dot = (Fy-self.d_v*self.v)/self.mass
        r_dot = (Mz-self.d_r*self.r)/self.inertia
        return u_dot, v_dot, r_dot

    def update(self, Fx, Fy, Mz, dt):
        u_dot, v_dot, r_dot = self.acceleration(Fx, Fy, Mz)
        self.u += u_dot*dt
        self.v += v_dot*dt
        self.r += r_dot*dt

        x_dot = self.u * np.cos(self.psi) - self.v * np.sin(self.psi)
        y_dot = self.u * np.sin(self.psi) + self.v * np.cos(self.psi)
        psi_dot = self.r

        self.x += x_dot * dt
        self.y += y_dot * dt
        self.psi += psi_dot * dt

    
