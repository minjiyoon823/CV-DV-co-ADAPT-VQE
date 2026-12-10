import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

# ==========================================
# 1. SYSTEM PARAMETERS
# ==========================================

J = 1.0           # Hopping strength
U = 2.0           # Interaction strength
N = 2             # Total number of bosons

# Fixed-particle-number basis:
# |2,0>, |1,1>, |0,2>
basis = [(N - k, k) for k in range(N + 1)]
dim = len(basis)

print("Fock basis:", basis)


# ==========================================
# 2. BOSONIC OPERATORS
# ==========================================

# Number operators
n0 = np.diag([state[0] for state in basis])
n1 = np.diag([state[1] for state in basis])

# a0^dagger a1 : moves a boson from site 1 to 0
hop01 = np.zeros((dim, dim), dtype=complex)

for col, (m0, m1) in enumerate(basis):
    if m1 > 0:
        new_state = (m0 + 1, m1 - 1)
        row = basis.index(new_state)
        hop01[row, col] = np.sqrt((m0 + 1) * m1)

hop10 = hop01.conj().T

# Hermitian hopping operator
X = hop01 + hop10


# ==========================================
# 3. BOSE-HUBBARD HAMILTONIAN
# ==========================================

I = np.eye(dim)

interaction = (U / 2) * (
    n0 @ (n0 - I) + n1 @ (n1 - I)
)

H = -J * X + interaction


# ==========================================
# 4. INITIAL STATE
# ==========================================

# Start in |2,0>
psi0 = np.zeros(dim, dtype=complex)
psi0[0] = 1.0


# ==========================================
# 5. CV-ADAPT OPERATOR POOL
# ==========================================

# Anti-Hermitian hopping generator
A1 = hop01 - hop10

# Interaction-assisted hopping generator
A2 = interaction @ X - X @ interaction

# Normalize the second generator
A2 = A2 / np.linalg.norm(A2)

pool = [A1, A2]
names = ["Hopping", "Interaction-assisted hopping"]


# ==========================================
# 6. BUILD THE VARIATIONAL STATE
# ==========================================

def make_state(params, selected):
    psi = psi0.copy()

    for theta, index in zip(params, selected):
        A = pool[index]
        psi = expm(theta * A) @ psi

    return psi


# ==========================================
# 7. ENERGY EXPECTATION VALUE
# ==========================================

def energy(params, selected):
    psi = make_state(params, selected)
    return float(np.real(np.vdot(psi, H @ psi)))


# ==========================================
# 8. CV-ADAPT GRADIENTS
# ==========================================

def operator_gradient(psi, A):
    commutator = H @ A - A @ H

    gradient = np.vdot(psi, commutator @ psi)

    return float(np.real(gradient))


# ==========================================
# 9. CV-CV-ADAPT LOOP
# ==========================================

selected = []
params = np.array([])
energy_history = []

max_steps = 10
gradient_tolerance = 1e-6

for step in range(max_steps):

    psi = make_state(params, selected)

    gradients = [
        operator_gradient(psi, A)
        for A in pool
    ]

    largest = int(np.argmax(np.abs(gradients)))
    max_gradient = abs(gradients[largest])

    print(f"\nStep {step + 1}")
    print("Energy:", energy(params, selected))
    print("Gradients:", gradients)
    print("Largest gradient:", max_gradient)

    if max_gradient < gradient_tolerance:
        print("Converged!")
        break

    # Add selected operator
    selected.append(largest)
    params = np.append(params, 0.0)

    # Optimize all circuit parameters
    result = minimize(
        energy,
        params,
        args=(selected,),
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 1000}
    )

    params = result.x
    current_energy = energy(params, selected)
    energy_history.append(current_energy)

    print("Selected:", names[largest])
    print("Optimized energy:", current_energy)


# ==========================================
# 10. EXACT DIAGONALIZATION
# ==========================================

exact_eigenvalues = np.linalg.eigvalsh(H)
exact_energy = exact_eigenvalues[0]

final_energy = energy(params, selected)

print("\n========== RESULTS ==========")
print("CV-CV-ADAPT energy:", final_energy)
print("Exact energy:", exact_energy)
print("Absolute error:", abs(final_energy - exact_energy))
print("Selected operators:", [names[i] for i in selected])
print("Parameters:", params)
