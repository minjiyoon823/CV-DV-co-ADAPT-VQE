import numpy as np

def qho_hamiltonian(N=4, lam=0.5, force=0.0):

    # Annihilation operator
    a = np.zeros((N, N), dtype=complex)

    for n in range(1, N):
        a[n-1, n] = np.sqrt(n)

    # Creation operator
    adag = a.conj().T

    # Position operator
    x = (a + adag) / np.sqrt(2)

    # Ordinary QHO Hamiltonian
    H0 = adag @ a + 0.5 * np.eye(N)

    # Anharmonic interaction
    H_anharmonic = lam * np.linalg.matrix_power(x, 4)

    # Linear perturbation
    H_force = force * x

    # Total Hamiltonian
    H = H0 + H_anharmonic + H_force

    return H, a, adag
