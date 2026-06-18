import numpy as np
import matplotlib.pyplot as plt

class NArmBandit:
    """N-armed bandit problem simulator"""
    
    def __init__(self, n_arms=10):
        """Initialize bandit with n arms, each with mean drawn from N(0,1)"""
        self.n_arms = n_arms
        self.q_star = np.random.randn(n_arms)  # True action values
        
    def pull(self, action):
        """Pull arm and get reward from N(q*(a), 1)"""
        return np.random.randn() + self.q_star[action]
    
    def optimal_action(self):
        """Return the optimal action"""
        return np.argmax(self.q_star)


class EpsilonGreedy:
    """Epsilon-greedy action selection"""
    
    def __init__(self, n_arms, epsilon):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.q_estimates = np.zeros(n_arms)  # Action value estimates
        self.action_counts = np.zeros(n_arms)  # Number of times each action taken
        
    def select_action(self):
        """Select action using epsilon-greedy strategy"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_arms)  # Explore
        else:
            return np.argmax(self.q_estimates)  # Exploit
    
    def update(self, action, reward):
        """Update action value estimate"""
        self.action_counts[action] += 1
        # Incremental update: Q(a) = Q(a) + 1/n * (R - Q(a))
        self.q_estimates[action] += (reward - self.q_estimates[action]) / self.action_counts[action]


class SoftmaxAction:
    """Softmax action selection which weighs each play by using action-value estimates"""
    def __init__(self, n_arms, temperature):
        self.n_arms = n_arms
        self.temperature = temperature
        self.q_estimates = np.zeros(n_arms)  # Action value estimates
        self.action_counts = np.zeros(n_arms)  # Number of times each action taken
        
    def select_action(self):
        """Select action using softmax strategy"""
        exp_q = np.exp((self.q_estimates - max(self.q_estimates))/ self.temperature)
        probabilities = exp_q / np.sum(exp_q)
        return np.random.choice(self.n_arms, p=probabilities)
    
    def update(self, action, reward):
        """Update action value estimate"""
        self.action_counts[action] += 1
        # Incremental update: Q(a) = Q(a) + 1/n * (R - Q(a))
        self.q_estimates[action] += (reward - self.q_estimates[action]) / self.action_counts[action]
    


def run_experiment_greedy(n_tasks=2000, n_arms=10, n_plays=1000, epsilons=[0, 0.01, 0.1]):
    """Run the n-armed bandit experiment"""
    
    results = {eps: {'rewards': np.zeros((n_tasks, n_plays)),
                     'optimal': np.zeros((n_tasks, n_plays))} 
               for eps in epsilons}
    
    for task in range(n_tasks):
        # Create a new bandit for this task
        bandit = NArmBandit(n_arms)
        optimal_action = bandit.optimal_action()
        
        # Test each epsilon value on this bandit
        for epsilon in epsilons:
            agent = EpsilonGreedy(n_arms, epsilon)
            
            for play in range(n_plays):
                action = agent.select_action()
                reward = bandit.pull(action)
                agent.update(action, reward)
                
                results[epsilon]['rewards'][task, play] = reward
                results[epsilon]['optimal'][task, play] = (action == optimal_action)
        
        if (task + 1) % 500 == 0:
            print(f"Completed {task + 1}/{n_tasks} tasks")
    
    return results

def run_experiment_softmax(n_tasks=2000, n_arms=10, n_plays=1000, temperatures=[0.1, 0.5, 1.0, 2.0]):
    """Run the n-armed bandit experiment with softmax action selection"""
    
    results = {temp: {'rewards': np.zeros((n_tasks, n_plays)),
                      'optimal': np.zeros((n_tasks, n_plays))} 
               for temp in temperatures}
    
    for task in range(n_tasks):
        # Create a new bandit for this task
        bandit = NArmBandit(n_arms)
        optimal_action = bandit.optimal_action()
        
        # Test each temperature value on this bandit
        for temperature in temperatures:
            agent = SoftmaxAction(n_arms, temperature)
            
            for play in range(n_plays):
                action = agent.select_action()
                reward = bandit.pull(action)
                agent.update(action, reward)
                
                results[temperature]['rewards'][task, play] = reward
                results[temperature]['optimal'][task, play] = (action == optimal_action)
        
        if (task + 1) % 500 == 0:
            print(f"Completed {task + 1}/{n_tasks} tasks")
    
    return results


def plot_results(results, epsilons, name, temp=False):
    """Plot average reward and % optimal action over time"""
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    clrs = ['green', 'blue', 'yellow', 'red']

    colors = {eps: clrs[i] for i, eps in enumerate(epsilons)}
    labels = {eps: f"τ={eps}" if temp else f"ε={eps}" for eps in epsilons}
    
    for epsilon in epsilons:
        avg_rewards = results[epsilon]['rewards'].mean(axis=0)
        pct_optimal = results[epsilon]['optimal'].mean(axis=0) * 100
        
        ax1.plot(avg_rewards, color=colors[epsilon], label=labels[epsilon], linewidth=1.5)
        ax2.plot(pct_optimal, color=colors[epsilon], label=labels[epsilon], linewidth=1.5)
    
    ax1.set_ylabel('Average\nReward', fontsize=12)
    ax1.set_ylim(0, 1.5)
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)
    
    ax2.set_xlabel('Plays', fontsize=12)
    ax2.set_ylabel('%\nOptimal\nAction', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='lower right')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'./n_armed_bandit/plots/{name}.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("\nRunning n-armed bandit with greedy selection...")
    print("This will take a few minutes...\n")
    
    # Run experiment with parameters from the paper
    epsilons = [0, 0.01, 0.1]
    results = run_experiment_greedy(n_tasks=1000, n_arms=10, n_plays=1000, epsilons=epsilons)
    plot_results(results, epsilons, name='greedy_bandit')
    
    print("\nFinal results (after 1000 plays):")
    for eps in epsilons:
        avg_reward = results[eps]['rewards'][:, -1].mean()
        pct_optimal = results[eps]['optimal'][:, -1].mean() * 100
        print(f"ε={eps:4.2f}: Avg Reward = {avg_reward:.3f}, % Optimal = {pct_optimal:.1f}%")


    # Run experiment with parameters from the paper
    print("\nRunning n-armed bandit with softmax selection...")
    print("This will take a few minutes...\n")
    
    temps = [0.0001, 0.1, 0.2, 4.0]
    results = run_experiment_softmax(n_tasks=1000, n_arms=10, n_plays=1000, temperatures=temps)
    plot_results(results, temps, name='softmax_bandit', temp=True)
    
    print("\nFinal results (after 1000 plays):")
    for temp in temps:
        avg_reward = results[temp]['rewards'][:, -1].mean()
        pct_optimal = results[temp]['optimal'][:, -1].mean() * 100
        print(f"τ={temp:4.2f}: Avg Reward = {avg_reward:.3f}, % Optimal = {pct_optimal:.1f}%")