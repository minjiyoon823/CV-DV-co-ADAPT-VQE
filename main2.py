"""Educational, verbose co-CV-ADAPT-style VQE driver.
Place this file beside hamiltonians.py, initial_states.py, operator_pools.py,
gradients.py, and costs.py; rename to main.py if desired.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from hamiltonians import qho_hamiltonian
from initial_states import vacuum_state
from operator_pools import co_adapt_pool
from gradients import calculate_all_gradients
from costs import operator_costs, calculate_scores

N = 4
LAMBDA = 0.5
FORCE = 0.2
MAX_ITERATIONS = 12
GRADIENT_TOLERANCE = 1e-8
USE_SUPERPOSITION = False
SHOW_MATRICES = False  # Set True to print the Hamiltonian and each chosen generator.


def energy(H, state):
    """E = <psi|H|psi>."""
    return float(np.vdot(state, H @ state).real)


def prepare_state(reference, generators, parameters):
    """|psi> = exp(theta_k A_k)...exp(theta_1 A_1)|reference>."""
    state = reference.copy()
    for A, theta in zip(generators, parameters):
        state = expm(theta * A) @ state
    return state


def print_state(state):
    """Print complex amplitudes and probabilities in the Fock basis."""
    for n, amplitude in enumerate(state):
        probability = abs(amplitude) ** 2
        print(f"    |{n}>: amplitude = {amplitude.real:+.6f}{amplitude.imag:+.6f}j, "
              f"probability = {probability:.6f}")


def main():
    np.set_printoptions(precision=5, suppress=True)
    print("=" * 76)
    print("CO-CV-ADAPT-STYLE VQE: STEP-BY-STEP EXPLANATION")
    print("=" * 76)
    print("Goal: approximate the lowest eigenvalue of an anharmonic oscillator.")
    print("Hamiltonian: H = a^dagger a + 1/2 I + lambda*x^4 + force*x")
    print("We use an N-level truncated oscillator represented by N x N matrices.")

    H, a, adag = qho_hamiltonian(N=N, lam=LAMBDA, force=FORCE)
    print("\n[STEP 1] CONSTRUCT THE HAMILTONIAN")
    print(f"  N = {N}, lambda = {LAMBDA}, force = {FORCE}")
    print("  This Hamiltonian defines which states have low or high energy.")
    if SHOW_MATRICES:
        print("  H =\n", H)
    exact_energy = float(np.linalg.eigvalsh(H)[0])
    print(f"  Exact lowest eigenvalue of this truncated matrix: {exact_energy:.10f}")
    print("  We use this exact value ONLY to benchmark the final result.")

    print("\n[STEP 2] PREPARE THE INITIAL REFERENCE STATE")
    reference = vacuum_state(N)
    if USE_SUPERPOSITION:
        reference = np.zeros(N, dtype=complex)
        reference[0] = reference[1] = 1 / np.sqrt(2)
        print("  Reference = (|0> + |1>)/sqrt(2).")
    else:
        print("  Reference = vacuum |0> (a simple guess, not necessarily the ground state).")
    print_state(reference)
    print(f"  Initial energy <reference|H|reference> = {energy(H, reference):.10f}")

    print("\n[STEP 3] BUILD THE CANDIDATE OPERATOR POOL")
    pool = co_adapt_pool(a, adag)
    costs = operator_costs()
    if set(pool) != set(costs):
        raise ValueError("Pool and cost dictionary must contain identical operator names.")
    if any(c <= 0 for c in costs.values()):
        raise ValueError("All operator costs must be positive.")
    for name in pool:
        print(f"  {name:<20} assumed cost = {costs[name]:.2f}")
    print("  These costs are illustrative weights, NOT measured hardware costs.")
    print("  For each A, the state transformation is U(theta) = exp(theta*A).")

    selected = []
    selected_names = []
    parameters = np.array([], dtype=float)
    state = reference.copy()
    total_cost = 0.0
    converged = False

    for iteration in range(1, MAX_ITERATIONS + 1):
        print("\n" + "=" * 76)
        print(f"CV-ADAPT ITERATION {iteration}")
        print("=" * 76)
        print(f"Current energy: {energy(H, state):.10f}")
        print("\n[STEP 4] CALCULATE OPERATOR-SELECTION GRADIENTS")
        print("  g_A = <psi|[H,A]|psi> where [H,A] = H*A - A*H.")
        print("  A large |g_A| indicates a strong first-order energy-change direction.")
        gradients = calculate_all_gradients(H, pool, state)
        scores = calculate_scores(gradients, costs)
        print("\n  " + f"{'Operator':<20} {'Gradient':>12} {'|Gradient|':>12} {'Cost':>8} {'Score':>12}")
        print("  " + "-" * 70)
        for name in pool:
            print("  " + f"{name:<20} {gradients[name]:>+12.6f} "
                  f"{abs(gradients[name]):>12.6f} {costs[name]:>8.2f} {scores[name]:>12.6f}")

        largest_gradient = max(abs(g) for g in gradients.values())
        print("\n[STEP 5] CHECK THE STOPPING CRITERION")
        print(f"  max |g_A| = {largest_gradient:.10e}; tolerance = {GRADIENT_TOLERANCE:.1e}")
        if largest_gradient < GRADIENT_TOLERANCE:
            converged = True
            print("  STOP: all candidate first-order gradients are below tolerance.")
            print("  Note: this does NOT by itself prove the exact ground state was reached.")
            break
        print("  Continue: at least one operator has a significant gradient.")

        print("\n[STEP 6] SELECT THE BEST COST-ADJUSTED OPERATOR")
        print("  Score(A) = |g_A| / assumed_cost(A).")
        best_name = max(pool, key=lambda name: scores[name])
        print(f"  Selected: {best_name}")
        print(f"  Gradient = {gradients[best_name]:+.8f}")
        print(f"  Cost = {costs[best_name]:.2f}; score = {scores[best_name]:.8f}")
        print("  This is a heuristic choice, not a guaranteed best energy improvement.")
        if SHOW_MATRICES:
            print("  Selected generator A =\n", pool[best_name])

        print("\n[STEP 7] ADD THE OPERATOR TO THE ANSATZ")
        selected.append(pool[best_name])
        selected_names.append(best_name)
        parameters = np.append(parameters, 0.0)
        print("  |psi(theta)> = exp(theta_k*A_k)...exp(theta_1*A_1)|reference>.")
        print("  Operator sequence (earliest applied first):")
        for k, name in enumerate(selected_names, 1):
            print(f"    A_{k} = {name}")
        print("  New theta starts at zero, so adding the operator initially changes nothing.")
        print("  Starting parameters:", np.round(parameters, 8))

        print("\n[STEP 8] CLASSICALLY OPTIMIZE ALL PARAMETERS")
        print("  Minimize E(theta_1,...,theta_k) = <psi(theta)|H|psi(theta)>.")
        print("  Previously chosen parameters are optimized AGAIN, not held fixed.")
        before_energy = energy(H, state)
        evaluations = [0]

        def objective(theta):
            evaluations[0] += 1
            return energy(H, prepare_state(reference, selected, theta))

        result = minimize(
            objective, parameters, method="BFGS",
            options={"gtol": 1e-9, "maxiter": 1000}
        )
        # BFGS may report precision loss even when a useful minimum is reached.
        # Retain the old parameters if the proposed result is higher in energy.
        candidate_parameters = np.asarray(result.x, dtype=float)
        candidate_energy = objective(candidate_parameters)
        if candidate_energy <= before_energy + 1e-10:
            parameters = candidate_parameters
        else:
            print("  WARNING: optimizer increased energy; keeping old parameters and new theta=0.")
        state = prepare_state(reference, selected, parameters)
        after_energy = energy(H, state)
        print("  Optimized parameters:", np.round(parameters, 8))
        print(f"  Energy evaluations in this optimization: {evaluations[0]}")
        print(f"  Optimizer message: {result.message}")
        print(f"  Energy before optimization: {before_energy:.10f}")
        print(f"  Energy after optimization:  {after_energy:.10f}")
        print(f"  Energy decrease: {before_energy - after_energy:.10f}")

        print("\n[STEP 9] UPDATE THE STATE AND TRACK ASSUMED COST")
        print("  Current state amplitudes and measurement probabilities:")
        print_state(state)
        total_cost += costs[best_name]
        print(f"  Cumulative assumed operator cost: {total_cost:.2f}")
        print("  Now repeat: recalculate all candidate gradients using this NEW state.")
    else:
        print("\nStopped because the maximum iteration count was reached.")

    print("\n" + "=" * 76)
    print("FINAL SUMMARY")
    print("=" * 76)
    print("Selected operators:", selected_names if selected_names else "None")
    print("Final parameters:", np.round(parameters, 8))
    print(f"Final variational energy: {energy(H, state):.10f}")
    print(f"Exact truncated-matrix ground energy: {exact_energy:.10f}")
    print(f"Absolute energy error: {abs(energy(H, state) - exact_energy):.10e}")
    print(f"Total assumed operator cost: {total_cost:.2f}")
    print(f"Converged by pool-gradient criterion: {converged}")
    print("Remember: this is a classical matrix simulation with a mixed encoded pool.")


if __name__ == "__main__":
    main()
