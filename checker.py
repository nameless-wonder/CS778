import torch
import torch.nn as nn
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random

!pip install swig
!pip install "gymnasium[box2d]"

def set_seed(seed, env):
    """Sets the seed for reproducibility."""
    # Seed the environment
    env.reset(seed=seed)
    env.action_space.seed(seed)

    # Seed libraries
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # For CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

'''
I have used a separate neural network for both policy and value.
While the implementations on web suggested a combined neural network, but in order to prevent gradient interference while training, i have used separate networks.
Both neural net have 3 hidden layers with 128 neurons each to prevent overcomplications. Policy net gives logits which are converted to softmax prob while Value net gives a single value.
'''

class PolicyNetDiscrete(nn.Module):
  def __init__(self, state_dim, action_dim, hidden_size):
    super(PolicyNetDiscrete, self).__init__()
    self.net = nn.Sequential(
        nn.Linear(state_dim, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, action_dim)
    )

  def forward(self,state):
    logits = self.net(state)
    softmax_distr = Categorical(logits = logits)
    return softmax_distr


class ValueNet(nn.Module):
  def __init__(self, state_dim,hidden_size):
    super(ValueNet, self).__init__()
    self.net = nn.Sequential(
        nn.Linear(state_dim, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, 1)
    )

  def forward(self,state):
    return self.net(state)

class PPODiscrete:
  def __init__ (self,env_name,hidden_size,lr_actor,lr_critic,gamma,gae_lambda,n_steps,max_timesteps,seed,entropy_b,ppo_epochs, ppo_epsilon, batch_size):
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    #init environment and getting state and action element dimensions
    self.env = gym.make(env_name)
    self.n_steps = n_steps
    self.gamma = gamma
    self.gae_lambda = gae_lambda
    self.seed = seed
    self.entropy_b = entropy_b
    self.entropy_b = entropy_b
    self.ppo_epochs = ppo_epochs
    self.ppo_epsilon = ppo_epsilon
    self.batch_size = batch_size
    dim_state = self.env.observation_space.shape[0]
    dim_action = self.env.action_space.n


    set_seed(seed,self.env)

    #init policy and value neural networks and their respective optimizer
    self.policy_net = PolicyNetDiscrete(dim_state, dim_action, hidden_size).to(self.device)
    self.value_net = ValueNet(dim_state,hidden_size).to(self.device)
    self.policy_opt = torch.optim.Adam(self.policy_net.parameters(),lr = lr_actor)
    self.val_opt = torch.optim.Adam(self.value_net.parameters(),lr = lr_critic)

  '''  Since A^_t = delta_t + gamma.lambda.A^_t+1, we use a dp-based recursive algorithm for this
    Here 'advantages' array stores the A^_t values and gae is the computed A^_t for the current iteration that changes iteratively.
  '''
  def _gae_computation(self,rewards,values,masks,nextval):
    Q_estimated = torch.zeros(self.n_steps).to(self.device)     # Since Expected value of Q over actions is V, hence we use approx sampled Q as the target for training value network
    advantages = torch.zeros(self.n_steps).to(self.device)      # stores advantage value(A^_t) at each timestep that we are going to compute
    gae = 0                                           # a useful loop variable for dp-algo
    for i in reversed(range(self.n_steps)):
      delta = rewards[i] + self.gamma*nextval*masks[i] - values[i]       # R_t + gamma.V_t+1 - V_t
      gae = delta + self.gamma*self.gae_lambda*masks[i]*gae                   #updating gae value
      advantages[i] = gae
      Q_estimated[i] = gae + values[i]
      nextval = values[i]
    return advantages, Q_estimated

  def train(self,max_timesteps):
    #for plotting purposes later
    allrewards = []
    timesteps = 0    #a global variable in this cell, keeps track of the time


    while timesteps < max_timesteps:
      #starting the state wiht the buit-in reset function of environment
      state = self.env.reset()[0]
      logprobs = []
      values = []
      rewards = []
      masks = []   # the environment may have steps that may lead to termination or truncation. This array flags the exact moment when this happens, to prevent 'next' evaluationa nd computation
      entropy = 0
      states_list = []  # this list stores states for future use
      actions_list = []  # stores actions for future use
      # the trajectory is rolled out for a fixed number of steps at a time for computation feasibility
      for _ in range(self.n_steps):
        state = torch.FloatTensor(state).to(self.device)   #numpy to tensor
        action_softmax_distr = self.policy_net(state)      #getting the softmax prob from policy neural net
        action = action_softmax_distr.sample()        # sampling an action from it
        value = self.value_net(state)                      #deriving the value at the current state using value_net
        states_list.append(state)                  #storing states
        actions_list.append(action.cpu().item())   #storing actions
        logprobs.append(action_softmax_distr.log_prob(action))      #storing log of prob (pi) for future computations
        values.append(value)                                        #stores value in the array 'values'
        next_state, reward, terminated, truncated, _ = self.env.step(action.cpu().numpy())   #taking the next step in this environment
        rewards.append(torch.FloatTensor([reward]).to(self.device))     #storing rewards

        #if the step results in truncation or termination, we need to mark it in mask appropriately and appropriately choose the state for the next step
        done = terminated or truncated
        masks.append(torch.FloatTensor([1 - int(done)]).to(self.device))

        entropy += action_softmax_distr.entropy().mean()

        if done:
          state = self.env.reset()[0]
        else:
          state = next_state

        timesteps += 1

      '''trajectory rollout stops , now we move a step forward as the next_state and nextval at this stage
        will be used in further computation of GAE to make things easier while using a loop
      '''
      nextstate = torch.FloatTensor(next_state).to(self.device) # numpy to tensor (just to be safe)
      nextval = self.value_net(nextstate)      # moving one step forward so as to start in reverse order in subsequent algorithm for calculating GAE

      # Since Expected value of Q over actions is V, hence we use approx sampled Q as the target for training value network
      # 'advantanges' stores advantage value(A^_t) at each timestep that we are going to compute
      advantages, Q_estimated = self._gae_computation(rewards, values, masks, nextval)
      
      # logprobs = torch.stack(logprobs)
      advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)   #normalizing advantages for easier compute and less variance

      # pred_vals = torch.cat(values).squeeze()                                 #the values we got from value_net are our predicted values
      # value_loss = (Q_estimated.detach() - pred_vals).pow(2).mean()           #Squared loss function, minimizing it is the optimization step here, to get V =~ E_a [Q]
      # #standard optimization functions
      # self.val_opt.zero_grad()
      # value_loss.backward()
      # self.val_opt.step()

      # #putting minus sign in policy loss since we want to do gradient ascent
      # policy_loss = -(logprobs * advantages.detach()).mean()   #loss taken from the algo in theory : log(pi).(f_w(s_t) - (R_t+gamma.f_w(s_t+1))) => log(pi).A^_t from previous computations
      # actor_loss = policy_loss - self.entropy_b * entropy
      # #standard opt functions
      # self.policy_opt.zero_grad()
      # actor_loss.backward()
      # self.policy_opt.step()

      logprobs = torch.stack(logprobs)
      #states_tensor = torch.FloatTensor(np.array(states_list)).to(self.device)
      states_tensor = torch.stack(states_list)
      actions_tensor = torch.LongTensor(actions_list).to(self.device)
      returns_tensor = Q_estimated

      for _ in range(self.ppo_epochs):
        # Shuffle the data for creating mini-batches
        indices = np.arange(self.n_steps)
        np.random.shuffle(indices)
        
        for start in range(0, self.n_steps, self.batch_size):
            end = start + self.batch_size
            batch_indices = indices[start:end]

            # Get data for the mini-batch
            batch_states = states_tensor[batch_indices]
            batch_actions = actions_tensor[batch_indices]
            batch_logprobs_old = logprobs[batch_indices]
            batch_advantages = advantages[batch_indices]
            batch_returns = returns_tensor[batch_indices]

            # --- Critic Update ---
            pred_vals = self.value_net(batch_states).squeeze()
            value_loss = (batch_returns.detach() - pred_vals).pow(2).mean()
            self.val_opt.zero_grad()
            value_loss.backward()
            self.val_opt.step()

            # --- Actor Update ---
            new_dist = self.policy_net(batch_states)
            new_logprobs = new_dist.log_prob(batch_actions)
            entropy = new_dist.entropy().mean()

            # Calculate the ratio for PPO
            ratio = torch.exp(new_logprobs - batch_logprobs_old.detach())

            # [cite_start]Calculate the two surrogate objectives from your lecture notes [cite: 595, 599]
            surr1 = ratio * batch_advantages.detach()
            surr2 = torch.clamp(ratio, 1.0 - self.ppo_epsilon, 1.0 + self.ppo_epsilon) * batch_advantages.detach()
            
            # The final PPO loss is the minimum of the two objectives
            policy_loss = -torch.min(surr1, surr2).mean()
            actor_loss = policy_loss - self.entropy_b * entropy

            self.policy_opt.zero_grad()
            actor_loss.backward()
            self.policy_opt.step()

      #testing

      if (timesteps // self.n_steps) % 1 == 0:   #just to prevent printing timsteps before N_steps (though can be ommitted)
        test_rewards = []
        for _ in range(5):
          test_state = self.env.reset()[0]
          episode_reward = 0
          for _ in range(500):
            test_state = torch.FloatTensor(test_state).to(self.device)
            action_softmax_distr = self.policy_net(test_state)
            action = action_softmax_distr.sample()
            next_test_state, reward, terminated, truncated, _ = self.env.step(action.cpu().numpy())
            test_state = next_test_state
            episode_reward += reward
            if (terminated or truncated):
              break
          test_rewards.append(episode_reward)
        avgreward = np.mean(test_rewards)
        allrewards.append(avgreward)
        print(f"Timesteps: {timesteps}, Average Reward: {avgreward:.2f}")
    plt.figure(figsize=(10, 5))
    plt.plot(allrewards)
    plt.title(f'Performance on {self.env} (Separate Networks)')
    plt.xlabel('Training Iterations')
    plt.ylabel('Average Reward')
    plt.grid(True)
    plt.show()

    self.env.close()

if __name__ == '__main__':
    # --- Configuration for CartPole-v1 ---
    config_cartpole = {
        "env_name": 'CartPole-v1',
        "hidden_size": 128,
        "lr_actor": 5e-4,
        "lr_critic": 5e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "n_steps": 128,
        "max_timesteps": 30000,
        "seed": 0,
        "entropy_b": 0,   #tried with 0.01 earlier but after achieving 500, due to instability it started performing poor, as some reward was also being given for exploration, hence I chose 0
        "ppo_epochs": 10,
        "ppo_epsilon": 0.2,
        "batch_size": 64
    }

    current_config = config_cartpole
    
   
    agent = PPODiscrete(**current_config)
    rewards_history = agent.train(current_config["max_timesteps"])