
import pennylane as qml
from pennylane import numpy as np

# Step 1: Define the hydrogen molecule
symbols = ["H", "H"]

geometry = np.array([
    [0.0, 0.0, -0.7],
    [0.0, 0.0,  0.7]
], requires_grad=False)

H, qubits = qml.qchem.molecular_hamiltonian(
    symbols, geometry
)

electrons = 2
hf_state = qml.qchem.hf_state(electrons, qubits)

# Step 2: Create the operator pool
singles, doubles = qml.qchem.excitations(
    electrons, qubits
)

operator_pool = (
    [qml.DoubleExcitation(0.0, wires=w) for w in doubles]
    + [qml.SingleExcitation(0.0, wires=w) for w in singles]
)

# Step 3: Define the initial circuit
dev = qml.device("default.qubit", wires=qubits)

@qml.qnode(dev)
def circuit():
    qml.BasisState(hf_state, wires=range(qubits))
    return qml.expval(H)

# Step 4: Run CV-ADAPT-VQE
opt = qml.optimize.AdaptiveOptimizer(
    param_steps=30,
    stepsize=0.2
)

for step in range(len(operator_pool)):
    circuit, energy, gradient = opt.step_and_cost(
        circuit,
        operator_pool,
        drain_pool=True
    )

    print("Step:", step + 1)
    print("Energy:", energy)
    print("Largest gradient:", gradient)

    if gradient < 1e-5:
        break

print("Final energy:", circuit())
print(qml.draw(circuit)())

