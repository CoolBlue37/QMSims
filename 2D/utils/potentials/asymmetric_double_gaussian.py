class AsymmetricDoubleGaussian:
    def __init__(self):
        pass

    def __call__(self, X, Y, size, xp):
        return (-8*xp.exp(
            -((X+2)**2+Y**2)/(2*0.8**2)
            )
            -5*xp.exp(
                -((X-2)**2+Y**2)/(2*1.0**2)
            )
            +0.15*X*Y*xp.exp(-(X**2+Y**2)/(2*3**2))
        )