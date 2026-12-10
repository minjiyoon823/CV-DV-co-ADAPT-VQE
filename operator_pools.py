
import numpy as np

def co_adapt_pool(a, adag):

    N = a.shape[0]

    if N != 4:
        raise ValueError(
            "This two-qubit pool requires N=4."
        )

    I = np.eye(2, dtype=complex)

    X = np.array([[0, 1],
                  [1, 0]], dtype=complex)

    Y = np.array([[0, -1j],
                  [1j, 0]], dtype=complex)

    X0 = np.kron(X, I)
    Y0 = np.kron(Y, I)

    X1 = np.kron(I, X)
    Y1 = np.kron(I, Y)

    pool = {
        "Qubit X0": 1j * X0,
        "Qubit Y0": 1j * Y0,
        "Qubit X1": 1j * X1,
        "Qubit Y1": 1j * Y1,
        "CV displacement": adag - a,
        "CV squeezing": adag @ adag - a @ a
    }

    return pool
