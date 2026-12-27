class PController:
    def __init__(self, K_p):
        self.K_p = K_p

    def compute(self, x_ref, x):
        e = x_ref - x
        F_x = self.K_p * e
        return F_x
    