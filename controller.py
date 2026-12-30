class PController:
    def __init__(self, K_p):
        self.K_p = K_p

    def compute(self, x_ref, x):
        e = x_ref - x
        F_x = self.K_p * e
        return F_x

class PDController:
    def __init__(self, K_p, K_d):
        self.K_p = K_p
        self.K_d = K_d
        
    def compute(self, x_ref, x, u):
        F_x = self.K_p*(x_ref - x) - self.K_d * u
        return F_x

class PIDController:
    def __init__(self, K_p, K_i, K_d):
        self.K_p = K_p
        self.K_i = K_i
        self.K_d = K_d
        self.integral = 0

    def compute(self, x_ref, x, u, dt):
        e = x_ref - x
        self.integral += e * dt
        F_x = self.K_p * e + self.K_i * self.integral - self.K_d * u
        return F_x
