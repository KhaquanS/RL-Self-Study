"""
This file includes the high level PPO class. 
PPO is an actor-critic Polciy Gradient method. Given a state, we take actions, 
estimate a value based on those actions, and use this estimate to train an optimal policy.
The policy aims to maximise the overall reward.
"""
import torch 
from torch.distributions import MultivariateNormal
from network import FFN
import torch.nn.functional as F
import numpy as np
import gym 


class PPO:
    def __init__(self, env):
        # environment info 
        self._init_hyperparams()
        self.env = env 
        self.in_dims = env.observation_space.shape[0]
        self.out_dims = env.action_space.shape[0]

        # initialise the actor and critic networks --> Step 1
        self.actor = FFN(self.in_dims, 64, self.out_dims) # output is a vector of action probabilities given an input state
        self.critic = FFN(self.in_dims, 64, 1) # outputs a scalar value estimate given an input state
        
        # initialise optimisers for actor and critic networks
        self.actor.optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr) # Adam optimizer for actor network
        self.critic.optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr) # Adam optimizer for critic network

    def _init_hyperparams(self, ):
        self.timesteps_per_batch = 2048
        self.max_timesteps_per_episode = 1000
        self.gamma = 0.99
        self.n_iterations = 10
        self.clip = 0.2
        self.lr = 1e-4

    def rollout(self):
        batch_obs = []
        batch_acts = []
        batch_log_probs = []
        batch_rews = []
        batch_lens = []

        t = 0
        while t < self.timesteps_per_batch:
            ep_rews = []

            obs, _ = self.env.reset()
            done = False

            for ep_t in range(self.max_timesteps_per_episode):
                batch_obs.append(obs)

                action, log_prob = self.get_action(obs)
                obs, rew, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                batch_acts.append(action)
                batch_log_probs.append(log_prob)
                ep_rews.append(rew)

                if done:
                    break

            batch_lens.append(ep_t + 1)
            batch_rews.append(ep_rews)
            t += ep_t + 1

        # All conversions outside the loop
        batch_obs = torch.tensor(np.array(batch_obs), dtype=torch.float)       
        batch_acts = torch.tensor(np.array(batch_acts), dtype=torch.float)
        batch_log_probs = torch.stack(batch_log_probs)
        batch_rtgs = self.compute_rtgs(batch_rews)                              

        return batch_obs, batch_acts, batch_log_probs, batch_rews, batch_rtgs, batch_lens
    
    def get_action(self, obs):
        # given an observation, get an action from the policy network and the log probability of that action
        mean = self.actor(obs) # get mean action from actor network given observation (i.e., get next token to generate given the prompt and completion so far)
        cov_mat = torch.diag(torch.full(size=(self.out_dims,), fill_value=0.5)) # create covariance matrix for multivariate normal distribution (assuming diagonal covariance with constant variance)

        dist = MultivariateNormal(mean, cov_mat) # create multivariate normal distribution with mean from actor network and covariance matrix
        action = dist.sample() # sample an action from the distribution (i.e., sample the next token to generate given the prompt and completion so far)
        log_prob = dist.log_prob(action) # get log probability of the action (i.e., log probability of generating that token given the prompt and completion so far)

        return action.detach().numpy(), log_prob.detach()

    def compute_rtgs(self, batch_rews):
        batch_rtgs = [] # rewards-to-go for each timestep in a batch, to be used as the "advantage" estimates when training our actor and critic networks
        # we start from the final token, discount its reward, accumulate it to the previous token's reward, and so on until we reach the first token
        for ep_rews in reversed(batch_rews):
            
            discounted_reward = 0
            
            for rew in reversed(ep_rews):
                discounted_reward = rew + self.gamma * discounted_reward # discount factor of 0.99
                batch_rtgs.insert(0, discounted_reward) # insert discounted reward at the beginning of batch_rtgs (so that rewards-to-go are in the same order as the original rewards)

        batch_rtgs = torch.tensor(batch_rtgs, dtype=torch.float) # convert batch_rtgs to tensor
        return batch_rtgs

    def evaluate(self, batch_obs, batch_acts):
        # given a batch of observations, get the value estimates from the critic network
        values = self.critic(batch_obs).squeeze() # get value estimates from critic network given batch of observations (i.e., get value estimates for each prompt and completion so far in the batch)

        # return log probs over actions for the current actor model 
        mean = self.actor(batch_obs) 
        cov_mat = torch.diag(torch.full(size=(self.out_dims,), fill_value=0.5)) 
        dist = MultivariateNormal(mean, cov_mat) 
        log_probs = dist.log_prob(batch_acts) # get log probabilities of the actions in batch_acts under the current policy

        return values, log_probs
    

    def learn(self, timesteps):
        t = 0

        while t < timesteps: # iterate over the number of timesteps we want to train for --> Step 2
            
            # Collect rollout from policy --> Step 3
            batch_obs, batch_acts, batch_log_probs, batch_rews, batch_rtgs, batch_lens = self.rollout() # collect a batch of data by acting in the environment with current policy and storing observations, actions, rewards, etc. for each timestep

            # Calculate advantages --> Step 5
            V, _ = self.evaluate(batch_obs, batch_acts) # get value estimates from critic network for each observation in
            A_k = batch_rtgs - V.detach() # calculate advantages by subtracting value estimates from rewards-to-go (i.e., advantage = reward-to-go - value estimate)
            # normalise advantages
            A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-8) # normalise advantages to have mean 0 and std 1 (i.e., standardise advantages)

            for _ in range(self.n_iterations): # for each iteration, update the actor and critic networks using the collected batch of data --> Step 6
                V, curr_log_probs = self.evaluate(batch_obs, batch_acts) # get value estimates and log probabilities of actions under current policy for each observation in batch

                # calculate ratios for clipped surrogate objective 
                ratios = torch.exp(curr_log_probs - batch_log_probs) # calculate ratios of current log proba to old log proba

                # calculate surrogate losses 
                surr1 = ratios * A_k # surrogate loss without clipping
                surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * A_k # surrogate loss with clipping (clip ratios to be within [0.8, 1.2])

                actor_loss = -torch.min(surr1, surr2).mean() # actor loss is negative of minimum of the two surrogate losses (we want to maximise the surrogate objective, hence the negative sign)
                critic_loss = F.mse_loss(V, batch_rtgs) # critic loss is mean squared error between value estimates and rewards-to-go

                # update actor and critic networks 
                self.actor.optimizer.zero_grad() # zero gradients for actor network
                actor_loss.backward() # backpropagate actor loss
                self.actor.optimizer.step() # update actor network parameters

                self.critic.optimizer.zero_grad() # zero gradients for critic network
                critic_loss.backward() # backpropagate critic loss
                self.critic.optimizer.step() # update critic network parameters
            
            t += sum(batch_lens) # update timesteps by adding the number of timesteps in the batch we just trained on



env = gym.make('Pendulum-v1')
model = PPO(env)
model.learn(10000)