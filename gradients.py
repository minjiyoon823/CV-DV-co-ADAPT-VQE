import numpy as np

def calculate_gradient(H, A, phi):

    commutator = H @ A - A @ H

    gradient = np.vdot(
        phi, commutator @ phi
    )

    return float(np.real(gradient))


def calculate_all_gradients(H, pool, phi):

    gradients = {}

    for name, A in pool.items():
        gradients[name] = calculate_gradient(
            H, A, phi
        )

    return gradients
