"""
Exercise 4.5 - Jack's Car Rental (Modified)
============================================
Modifications from original problem:
1. One of Jack's employees at location 1 shuttles one car to location 2 for FREE each night
   (so moving 1 car from loc1->loc2 costs $0 instead of $2; additional cars still cost $2 each)
2. If more than 10 cars are kept overnight at a location (after moving),
   an additional $4 parking cost is incurred (independent of how many extra cars)

Original problem parameters:
- Max 20 cars per location
- Max 5 cars moved per night
- Rental requests: Poisson(lambda=3) at loc1, Poisson(lambda=4) at loc2
- Returns:         Poisson(lambda=3) at loc1, Poisson(lambda=2) at loc2
- Reward: +$10 per rental, -$2 per car moved (modified below)
- Discount: gamma = 0.9
"""

import numpy as np
from scipy.stats import poisson
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ─────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────
MAX_CARS       = 20          # max cars per location
MAX_MOVE       = 5           # max cars moved per night
RENTAL_REWARD  = 10          # $ per rental
MOVE_COST      = 2           # $ per car moved (base)
PARKING_COST   = 4           # $ extra if >10 cars overnight
PARKING_LIMIT  = 10          # threshold for extra parking cost
DISCOUNT       = 0.9         # gamma

# Poisson parameters
LAMBDA_REQ_1   = 3           # rental requests loc 1
LAMBDA_REQ_2   = 4           # rental requests loc 2
LAMBDA_RET_1   = 3           # returns loc 1
LAMBDA_RET_2   = 2           # returns loc 2

POISSON_UPPER  = 11          # truncate Poisson at this value
THETA          = 1e-4        # convergence threshold for policy evaluation


# ─────────────────────────────────────────
# PRECOMPUTE POISSON PROBABILITIES
# ─────────────────────────────────────────
def poisson_probs(lam: int, upper: int) -> np.ndarray:
    """Return P(X=0), P(X=1), ..., P(X=upper-1) for Poisson(lam),
    with the last bucket absorbing the tail probability."""
    probs = np.array([poisson.pmf(n, lam) for n in range(upper)])
    probs[-1] += 1 - probs.sum()          # absorb tail into last bucket
    return probs


PROBS_REQ_1 = poisson_probs(LAMBDA_REQ_1, POISSON_UPPER)
PROBS_REQ_2 = poisson_probs(LAMBDA_REQ_2, POISSON_UPPER)
PROBS_RET_1 = poisson_probs(LAMBDA_RET_1, POISSON_UPPER)
PROBS_RET_2 = poisson_probs(LAMBDA_RET_2, POISSON_UPPER)


# ─────────────────────────────────────────
# MOVING COST  (Exercise 4.5 modification)
# ─────────────────────────────────────────
def moving_cost(action: int) -> float:
    """
    action > 0 : move cars from loc1 -> loc2
    action < 0 : move cars from loc2 -> loc1

    Modification: first car moved loc1->loc2 is FREE (employee shuttle).
    All other moves cost $2/car.
    """
    if action == 0:
        return 0.0
    elif action > 0:
        # first car free, rest cost $2
        return MOVE_COST * max(action - 1, 0)
    else:
        # moving from loc2->loc1, all cars cost $2
        return MOVE_COST * abs(action)


# ─────────────────────────────────────────
# PARKING COST  (Exercise 4.5 modification)
# ─────────────────────────────────────────
def parking_cost(n1_after_move: int, n2_after_move: int) -> float:
    """$4 extra cost if either location holds >10 cars overnight."""
    cost = 0.0
    if n1_after_move > PARKING_LIMIT:
        cost += PARKING_COST
    if n2_after_move > PARKING_LIMIT:
        cost += PARKING_COST
    return cost


# ─────────────────────────────────────────
# EXPECTED RETURN FOR ONE LOCATION
# (vectorised over all starting counts)
# ─────────────────────────────────────────
def expected_return_single(
    n_cars: int,
    probs_req: np.ndarray,
    probs_ret: np.ndarray,
) -> tuple[float, float]:
    """
    For a location starting the day with `n_cars` cars:
    Returns (expected_reward, expected_next_state_contribution_array).

    We return:
        reward  : expected rental income
        E[n']   : expected number of cars at end of day (as a distribution)

    Actually we return a full transition: dict of (next_state -> prob * reward).
    For efficiency, returns (expected_reward, next_state_probs) where
    next_state_probs[s'] = P(end_of_day state = s').
    """
    expected_reward    = 0.0
    next_state_probs   = np.zeros(MAX_CARS + 1)

    for req, p_req in enumerate(probs_req):
        # actual rentals limited by available cars
        actual_rent  = min(req, n_cars)
        reward       = actual_rent * RENTAL_REWARD
        after_rent   = n_cars - actual_rent

        for ret, p_ret in enumerate(probs_ret):
            # returns capped at MAX_CARS
            after_ret   = min(after_rent + ret, MAX_CARS)
            prob        = p_req * p_ret
            expected_reward           += prob * reward
            next_state_probs[after_ret]+= prob

    return expected_reward, next_state_probs


# ─────────────────────────────────────────
# PRECOMPUTE PER-LOCATION TRANSITIONS
# ─────────────────────────────────────────
def precompute_transitions() -> tuple:
    """
    Returns two arrays of shape (MAX_CARS+1,):
        exp_reward_1[n]  : expected reward at loc1 when starting with n cars
        exp_reward_2[n]  : expected reward at loc2 when starting with n cars
        trans_1[n, n']   : P(next_state=n' | start=n) at loc1
        trans_2[n, n']   : P(next_state=n' | start=n) at loc2
    """
    exp_reward_1 = np.zeros(MAX_CARS + 1)
    exp_reward_2 = np.zeros(MAX_CARS + 1)
    trans_1      = np.zeros((MAX_CARS + 1, MAX_CARS + 1))
    trans_2      = np.zeros((MAX_CARS + 1, MAX_CARS + 1))

    for n in range(MAX_CARS + 1):
        r1, t1 = expected_return_single(n, PROBS_REQ_1, PROBS_RET_1)
        r2, t2 = expected_return_single(n, PROBS_REQ_2, PROBS_RET_2)
        exp_reward_1[n]   = r1
        exp_reward_2[n]   = r2
        trans_1[n]        = t1
        trans_2[n]        = t2

    return exp_reward_1, exp_reward_2, trans_1, trans_2


# ─────────────────────────────────────────
# STATE VALUE COMPUTATION
# ─────────────────────────────────────────
def compute_state_value(
    s1: int, s2: int, action: int,
    V: np.ndarray,
    exp_reward_1: np.ndarray,
    exp_reward_2: np.ndarray,
    trans_1: np.ndarray,
    trans_2: np.ndarray,
) -> float:
    """
    Compute the expected value of taking `action` in state (s1, s2).
    action: number of cars moved from loc1 to loc2 (negative = loc2->loc1)
    """
    # --- overnight move ---
    actual_move = np.clip(action, -s2, s1)           # can't move more than available
    actual_move = np.clip(actual_move, -MAX_MOVE, MAX_MOVE)

    n1 = s1 - actual_move
    n2 = s2 + actual_move

    # clamp (shouldn't be needed after clip, but safety)
    n1 = int(np.clip(n1, 0, MAX_CARS))
    n2 = int(np.clip(n2, 0, MAX_CARS))

    cost = moving_cost(actual_move) + parking_cost(n1, n2)

    # --- expected daily operations ---
    r1    = exp_reward_1[n1]
    r2    = exp_reward_2[n2]
    total_reward = -cost + r1 + r2

    # --- expected next state value ---
    # P(s1'=i, s2'=j) = trans_1[n1,i] * trans_2[n2,j]  (independent)
    # E[V(s')] = sum_{i,j} P(s1'=i)*P(s2'=j)*V[i,j]
    #          = trans_1[n1] @ V @ trans_2[n2]
    expected_V = trans_1[n1] @ V @ trans_2[n2]

    return total_reward + DISCOUNT * expected_V


# ─────────────────────────────────────────
# POLICY EVALUATION
# ─────────────────────────────────────────
def policy_evaluation(
    policy: np.ndarray,
    V: np.ndarray,
    exp_reward_1, exp_reward_2,
    trans_1, trans_2,
) -> np.ndarray:
    """
    Iteratively evaluate the given policy until convergence (in-place update of V).
    Returns the updated V.
    """
    iteration = 0
    while True:
        delta = 0.0
        for s1 in range(MAX_CARS + 1):
            for s2 in range(MAX_CARS + 1):
                v_old  = V[s1, s2]
                action = policy[s1, s2]
                V[s1, s2] = compute_state_value(
                    s1, s2, action, V,
                    exp_reward_1, exp_reward_2, trans_1, trans_2
                )
                delta = max(delta, abs(V[s1, s2] - v_old))
        iteration += 1
        print(f"  Policy evaluation iteration {iteration:3d} | delta = {delta:.6f}")
        if delta < THETA:
            break
    return V


# ─────────────────────────────────────────
# POLICY IMPROVEMENT
# ─────────────────────────────────────────
def policy_improvement(
    policy: np.ndarray,
    V: np.ndarray,
    exp_reward_1, exp_reward_2,
    trans_1, trans_2,
) -> tuple[np.ndarray, bool]:
    """
    Greedily improve the policy w.r.t. current V.
    Returns (new_policy, policy_stable).
    """
    policy_stable = True
    new_policy    = np.zeros_like(policy)

    for s1 in range(MAX_CARS + 1):
        for s2 in range(MAX_CARS + 1):
            old_action = policy[s1, s2]
            action_values = {}
            for a in range(-MAX_MOVE, MAX_MOVE + 1):
                # feasibility check
                if a > s1 or -a > s2:
                    continue
                action_values[a] = compute_state_value(
                    s1, s2, a, V,
                    exp_reward_1, exp_reward_2, trans_1, trans_2
                )
            best_action = max(action_values, key=action_values.get)
            new_policy[s1, s2] = best_action
            if best_action != old_action:
                policy_stable = False

    return new_policy, policy_stable


# ─────────────────────────────────────────
# POLICY ITERATION (main loop)
# ─────────────────────────────────────────
def policy_iteration() -> tuple[np.ndarray, np.ndarray, list]:
    """
    Run policy iteration from scratch.
    Returns (optimal_policy, optimal_V, policy_history).
    """
    print("Precomputing transitions...")
    exp_reward_1, exp_reward_2, trans_1, trans_2 = precompute_transitions()

    V      = np.zeros((MAX_CARS + 1, MAX_CARS + 1))
    policy = np.zeros((MAX_CARS + 1, MAX_CARS + 1), dtype=int)   # π₀: never move

    policy_history = [policy.copy()]
    pi_idx = 0

    while True:
        print(f"\n── Policy Iteration Step {pi_idx} ──")
        print("  Evaluating policy...")
        V = policy_evaluation(
            policy, V,
            exp_reward_1, exp_reward_2, trans_1, trans_2
        )

        print("  Improving policy...")
        policy, stable = policy_improvement(
            policy, V,
            exp_reward_1, exp_reward_2, trans_1, trans_2
        )
        pi_idx += 1
        policy_history.append(policy.copy())
        print(f"  Policy stable: {stable}")

        if stable:
            print("\n✓ Converged to optimal policy!")
            break

    return policy, V, policy_history


# ─────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────
def plot_results(policy_history: list, V_star: np.ndarray):
    """Reproduce Figure 4.4-style plots for the modified problem."""
    n_policies = len(policy_history)
    n_cols     = min(n_policies, 3)
    n_rows     = (n_policies + n_cols - 1) // n_cols + 1   # +1 row for V*

    fig = plt.figure(figsize=(5 * n_cols, 4 * n_rows))
    fig.suptitle("Exercise 4.5 — Jack's Car Rental (Modified)\nPolicy Iteration Results",
                 fontsize=14, fontweight='bold', y=1.01)

    cmap_policy = plt.cm.RdBu
    cmap_value  = plt.cm.viridis

    # Plot each policy
    for i, pol in enumerate(policy_history):
        ax = fig.add_subplot(n_rows, n_cols, i + 1)
        im = ax.imshow(
            pol, origin='lower',
            cmap=cmap_policy,
            vmin=-MAX_MOVE, vmax=MAX_MOVE,
            aspect='auto'
        )
        ax.set_title(f'π_{i}', fontsize=12)
        ax.set_xlabel('#Cars at Loc 2')
        ax.set_ylabel('#Cars at Loc 1')
        plt.colorbar(im, ax=ax, label='Cars moved\n(+: loc1→2, −: loc2→1)')

    # Plot V*
    ax_v = fig.add_subplot(n_rows, n_cols, n_rows * n_cols)
    im_v = ax_v.imshow(
        V_star, origin='lower',
        cmap=cmap_value,
        aspect='auto'
    )
    ax_v.set_title('V* (Optimal Value Function)', fontsize=12)
    ax_v.set_xlabel('#Cars at Loc 2')
    ax_v.set_ylabel('#Cars at Loc 1')
    plt.colorbar(im_v, ax=ax_v, label='Value ($)')

    plt.tight_layout()
    plt.savefig('results.png',
                dpi=150, bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────
if __name__ == '__main__':
    optimal_policy, V_star, history = policy_iteration()

    print("\n── Optimal Policy (rows=loc1, cols=loc2) ──")
    print("(Positive = move loc1→loc2, Negative = move loc2→loc1)")
    print(np.flipud(optimal_policy))

    plot_results(history, V_star)
    print("\nDone.")