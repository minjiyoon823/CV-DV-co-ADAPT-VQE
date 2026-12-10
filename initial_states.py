import numpy as np

def vacuum_state(N=4):
    phi0 = np.zeros(N, dtype=complex)
    phi0[0] = 1.0

    return phi0
