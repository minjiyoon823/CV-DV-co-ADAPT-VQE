import pennylane as qml
from pennylane import numpy as np
from itertools import combinations

# -----------------------------------
# 1. Molecular Hamiltonian
# -----------------------------------

symbols = ["H", "H"]

coordinates = np.array([
    [0.0, 0.0, -0.6614],
    [0.0, 0.0,  0.6614]
])

H, n_qubits = qml.qchem.molecular_hamiltonian(
    symbols,
    coordinates,
    charge=0,
    mult=1,
    basis="sto-3g"
)

electrons = 2
hf_state = qml.qchem.hf_state(electrons, n_qubits)

print("Number of qubits:", n_qubits)
print("Hartree-Fock state:", hf_state)

# -----------------------------------
# 2. Operator pool
# -----------------------------------

singles, doubles = qml.qchem.excitations(
    electrons, n_qubits
)

pool = (
    [("single", tuple(s)) for s in singles]
    + [("double", tuple(d)) for d in doubles]
)

print("Operator pool:", pool)

# -----------------------------------
# 3. Quantum circuit
# -----------------------------------

dev = qml.device("default.qubit", wires=n_qubits)

def apply_operator(op, theta):
    kind, wires = op

    if kind == "single":
        qml.SingleExcitation(theta, wires=list(wires))
    else:
        qml.DoubleExcitation(theta, wires=list(wires))


@qml.qnode(dev, interface="autograd")
def energy_circuit(params, operators):

    qml.BasisState(hf_state, wires=range(n_qubits))

    for theta, op in zip(params, operators):
        apply_operator(op, theta)

    return qml.expval(H)


# -----------------------------------
# 4. Optimize circuit parameters
# -----------------------------------

def optimize(operators, initial_params=None,
             steps=150, stepsize=0.15):

    if initial_params is None:
        params = np.zeros(
            len(operators), requires_grad=True
        )
    else:
        params = np.array(
            initial_params, requires_grad=True
        )

    optimizer = qml.AdamOptimizer(stepsize=stepsize)

    for step in range(steps):
        params = optimizer.step(
            lambda p: energy_circuit(p, operators),
            params
        )

    return params, float(energy_circuit(params, operators))


# -----------------------------------
# 5. Cooperative pair selection
# -----------------------------------

def select_best_pair(selected_ops, selected_params,
                     available_pool):

    best_energy = float("inf")
    best_pair = None
    best_params = None

    for pair in combinations(available_pool, 2):

        trial_ops = selected_ops + list(pair)

        trial_params = np.concatenate([
            np.array(selected_params),
            np.zeros(2)
        ])

        params, energy = optimize(
            trial_ops,
            initial_params=trial_params,
            steps=100
        )

        print("Testing pair:", pair, "Energy:", energy)

        if energy < best_energy:
            best_energy = energy
            best_pair = pair
            best_params = params

    return best_pair, best_params, best_energy


# -----------------------------------
# 6. Co-CV-ADAPT loop
# -----------------------------------

selected_ops = []
selected_params = np.array([])

available_pool = pool.copy()

max_iterations = 3
energy_tolerance = 1e-7

previous_energy = float(
    energy_circuit(np.array([]), [])
)

print("Initial energy:", previous_energy)

for iteration in range(max_iterations):

    if len(available_pool) < 2:
        break

    print("\nIteration:", iteration + 1)

    pair, trial_params, trial_energy = select_best_pair(
        selected_ops,
        selected_params,
        available_pool
    )

    improvement = previous_energy - trial_energy

    print("Selected pair:", pair)
    print("Energy improvement:", improvement)

    if improvement < energy_tolerance:
        print("Converged.")
        break

    selected_ops.extend(pair)

    for op in pair:
        available_pool.remove(op)

    selected_params, current_energy = optimize(
        selected_ops,
        initial_params=trial_params,
        steps=200
    )

    previous_energy = current_energy

    print("Optimized energy:", current_energy)


# -----------------------------------
# 7. Final results
# -----------------------------------

print("\nFinal Co-CV-ADAPT energy:", previous_energy)
print("Selected operators:", selected_ops)
print("Parameters:", selected_params)

print(
    qml.draw(energy_circuit)(
        selected_params, selected_ops
    )
)
