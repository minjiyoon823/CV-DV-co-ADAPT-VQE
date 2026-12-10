import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from hamiltonians import qho_hamiltonian
from initial_states import vacuum_state
from operator_pools import co_adapt_pool
from gradients import calculate_all_gradients
from costs import operator_costs, calculate_scores

# Settings
N = 4
LAMBDA = 0.5
FORCE = 0.2

MAX_ITERATIONS = 12
GRADIENT_TOLERANCE = 1e-8
ENERGY_TOLERANCE = 1e-9


def prepare_state(reference, selected, parameters):
    state = reference.copy()

    for A, theta in zip(selected, parameters):
        state = expm(theta * A) @ state

    return state


def expectation_energy(H, state):
    return float(np.real(np.vdot(state, H @ state)))


def main():

    # 1. Hamiltonian
    H, a, adag = qho_hamiltonian(
        N=N, lam=LAMBDA, force=FORCE
    )

    exact_energy = np.linalg.eigvalsh(H)[0]

    # 2. Initial state and operator pool
    reference = vacuum_state(N)
    pool = co_adapt_pool(a, adag)
    costs = operator_costs()

    if set(pool) != set(costs):
        raise ValueError("Pool and cost names must match.")

    if any(cost <= 0 for cost in costs.values()):
        raise ValueError("Costs must be positive.")

    selected = []
    selected_names = []
    parameters = np.array([], dtype=float)

    state = reference.copy()
    total_cost = 0.0

    print("=== co-CV-ADAPT-VQE ===")
    print(f"Lambda: {LAMBDA}")
    print(f"Force: {FORCE}")
    print(f"Initial energy: {expectation_energy(H, state):.10f}")
    print(f"Exact truncated energy: {exact_energy:.10f}")

    # 3. CV-ADAPT iterations
    for iteration in range(1, MAX_ITERATIONS + 1):

        gradients = calculate_all_gradients(H, pool, state)
        scores = calculate_scores(gradients, costs)

        print(f"\n===== Iteration {iteration} =====")
        print(f"{'Operator':<20} {'Gradient':>14} "
              f"{'Cost':>8} {'Score':>14}")

        for name in pool:
            print(
                f"{name:<20} "
                f"{gradients[name]:>14.6e} "
                f"{costs[name]:>8.2f} "
                f"{scores[name]:>14.6e}"
            )

        largest_gradient = max(
            abs(g) for g in gradients.values()
        )

        print(f"\nLargest gradient: {largest_gradient:.6e}")

        # Gradient convergence
        if largest_gradient < GRADIENT_TOLERANCE:
            print("Converged: gradient tolerance reached.")
            break

        best_name = max(scores, key=scores.get)

        print(f"Selected operator: {best_name}")
        print(f"Selected score: {scores[best_name]:.6e}")

        # Save previous solution
        old_parameters = parameters.copy()
        old_state = state.copy()
        old_energy = expectation_energy(H, state)

        # Add new operator
        selected.append(pool[best_name])
        selected_names.append(best_name)
        initial_guess = np.append(parameters, 0.0)

        # Optimize all parameters
        def objective(theta):
            psi = prepare_state(reference, selected, theta)
            return expectation_energy(H, psi)

        result = minimize(
            objective,
            initial_guess,
            method="BFGS",
            options={
                "gtol": 1e-8,
                "maxiter": 1000
            }
        )

        new_parameters = result.x
        new_state = prepare_state(
            reference, selected, new_parameters
        )

        new_energy = expectation_energy(H, new_state)
        energy_improvement = old_energy - new_energy

        print(f"Energy improvement: {energy_improvement:.6e}")

        # Reject ineffective operator
        if energy_improvement < ENERGY_TOLERANCE:
            selected.pop()
            selected_names.pop()

            parameters = old_parameters
            state = old_state

            print("Stopped: no significant energy improvement.")
            print("Last operator rejected.")
            break

        # Accept updated state
        parameters = new_parameters
        state = new_state
        total_cost += costs[best_name]

        print("Updated ansatz:")
        print(" -> ".join(selected_names))
        print("Parameters:", np.round(parameters, 8))
        print(f"Updated energy: {new_energy:.10f}")
        print(f"Energy error: {abs(new_energy-exact_energy):.6e}")
        print(f"Total assumed cost: {total_cost:.2f}")

        if not result.success:
            print("Optimizer warning:", result.message)

    else:
        print("\nMaximum iterations reached.")

    # 4. Final results
    final_energy = expectation_energy(H, state)

    print("\n========== FINAL RESULTS ==========")
    print("Selected operators:", selected_names)
    print("Final parameters:", np.round(parameters, 8))
    print(f"Final energy: {final_energy:.10f}")
    print(f"Exact truncated energy: {exact_energy:.10f}")
    print(f"Energy error: {abs(final_energy-exact_energy):.6e}")
    print(f"Total assumed operator cost: {total_cost:.2f}")


if __name__ == "__main__":
    main()
