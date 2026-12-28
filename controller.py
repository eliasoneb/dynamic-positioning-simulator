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