import os
import torch as T
import torch.nn.functional as F
import numpy as np
from buffer import ReplayBuffer
from networks import CriticNetwork, ActorNetwork

class Agent:
    def __init__(self, actor_learning_rate, critic_learning_rate, input_dims, tau, env, gamma = 0.99, update_actor_interval = 2, warmup = 1000, n_actions = 2, max_size = 100000, layer1_size = 256, layer2_size = 128, batch_size = 100, noise = 0.1):
        self.gamma = gamma
        self.tau = tau
        self.memory = ReplayBuffer(max_size, input_dims, n_actions)
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.max_action = env.action_space.high
        self.min_action = env.action_space.low
        self.update_actor_iter = update_actor_interval
        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate
        self.learn_step_cntr = 0
        self.time_step = 0
        self.warmup = warmup
        self.noise = noise


        #Create the networks
        self.actor = ActorNetwork(input_dims, n_actions=n_actions, fc1_dims=layer1_size, fc2_dims=layer2_size, learning_rate=actor_learning_rate, name='actor')
        self.critic_1 = CriticNetwork(input_dims, n_actions=n_actions, fc1_dims=layer1_size, fc2_dims=layer2_size, learning_rate=critic_learning_rate, name='critic_1')
        self.critic_2 = CriticNetwork(input_dims, n_actions=n_actions, fc1_dims=layer1_size, fc2_dims=layer2_size, learning_rate=critic_learning_rate, name='critic_2')

        # Create the target networks
        self.target_actor = ActorNetwork(input_dims, n_actions=n_actions, fc1_dims=layer1_size, fc2_dims=layer2_size, learning_rate=actor_learning_rate, name='target_actor')
        self.target_critic_1 = CriticNetwork(input_dims, n_actions=n_actions, fc1_dims=layer1_size, fc2_dims=layer2_size, learning_rate=critic_learning_rate, name='target_critic_1')
        self.target_critic_2 = CriticNetwork(input_dims, n_actions=n_actions, fc1_dims=layer1_size, fc2_dims=layer2_size, learning_rate=critic_learning_rate, name='target_critic_2')

        self.noise_clip = noise

        self.update_network_parameters(tau=1)

    def choose_action(self, observation, validation=False):
        if self.time_step < self.warmup:
            mu = T.tensor(np.random.normal(scale=self.noise, size=(self.n_actions,)), dtype=T.float).to(self.actor.device)
        else:
            state = T.tensor(observation, dtype=T.float).to(self.actor.device)
            mu = self.actor.forward(state).to(self.actor.device)

        mu_prime = mu + T.tensor(np.random.normal(scale=self.noise), dtype=T.float).to(self.actor.device)
        mu_prime = T.clamp(mu_prime, self.min_action[0], self.max_action[0])

        self.time_step += 1
        return mu_prime.cpu().detach().numpy()
    
    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(state, action, reward, new_state, done)

    def learn(self): 
        if self.memory.mem_cntr < self.batch_size:
            return

        state, action, reward, new_state, done = self.memory.sample_buffer(self.batch_size)

        reward = T.tensor(reward, dtype=T.float).to(self.critic_1.device)
        done = T.tensor(done).to(self.critic_1.device)
        state = T.tensor(state, dtype=T.float).to(self.critic_1.device)
        new_state = T.tensor(new_state, dtype=T.float).to(self.critic_1.device)
        action = T.tensor(action, dtype=T.float).to(self.critic_1.device)

        target_actions = self.target_actor.forward(new_state)
        noise = T.clamp(T.tensor(np.random.normal(scale=self.noise_clip), dtype=T.float).to(self.critic_1.device), -self.noise_clip, self.noise_clip)
        target_actions = T.clamp(target_actions + noise, self.min_action[0], self.max_action[0])

        q1_ = self.target_critic_1.forward(new_state, target_actions)
        q2_ = self.target_critic_2.forward(new_state, target_actions)
        q1_[done] = 0.0
        q2_[done] = 0.0

        critic_value_ = T.min(q1_, q2_)
        target = reward + self.gamma*critic_value_
        target = target.view(self.batch_size, 1)

        # Update Critic 1
        current_q1 = self.critic_1.forward(state, action)
        critic_1_loss = F.mse_loss(current_q1, target)

        self.critic_1.optim.zero_grad()
        critic_1_loss.backward()
        self.critic_1.optim.step()

        # Update Critic 2
        current_q2 = self.critic_2.forward(state, action)
        critic_2_loss = F.mse_loss(current_q2, target)

        self.critic_2.optim.zero_grad()
        critic_2_loss.backward()
        self.critic_2.optim.step()

        # Update Actor
        if self.learn_step_cntr % self.update_actor_iter == 0:
            actor_loss = -self.critic_1.forward(state, self.actor.forward(state))
            actor_loss = T.mean(actor_loss)

            self.actor.optim.zero_grad()
            actor_loss.backward()
            self.actor.optim.step()

            self.update_network


    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        actor_params = self.actor.named_parameters()
        critic_1_params = self.critic_1.named_parameters()
        critic_2_params = self.critic_2.named_parameters()
        target_actor_params = self.target_actor.named_parameters()
        target_critic_1_params = self.target_critic_1.named_parameters()
        target_critic_2_params = self.target_critic_2.named_parameters()

        actor_state_dict = dict(actor_params)
        critic_1_state_dict = dict(critic_1_params)
        critic_2_state_dict = dict(critic_2_params)
        target_actor_state_dict = dict(target_actor_params)
        target_critic_1_state_dict = dict(target_critic_1_params)
        target_critic_2_state_dict = dict(target_critic_2_params)

        for name in actor_state_dict:
            actor_state_dict[name] = tau*actor_state_dict[name].clone() + (1-tau)*target_actor_state_dict[name].clone()

        for name in critic_1_state_dict:
            critic_1_state_dict[name] = tau*critic_1_state_dict[name].clone() + (1-tau)*target_critic_1_state_dict[name].clone()

        for name in critic_2_state_dict:
            critic_2_state_dict[name] = tau*critic_2_state_dict[name].clone() + (1-tau)*target_critic_2_state_dict[name].clone()

        self.target_actor.load_state_dict(actor_state_dict)
        self.target_critic_1.load_state_dict(critic_1_state_dict)
        self.target_critic_2.load_state_dict(critic_2_state_dict)

    def save_models(self):
        print('... saving models ...')
        self.actor.save_checkpoint()
        self.target_actor.save_checkpoint()
        self.critic_1.save_checkpoint()
        self.critic_2.save_checkpoint()
        self.target_critic_1.save_checkpoint()
        self.target_critic_2.save_checkpoint()

    def load_models(self):
        print('... loading models ...')
        self.actor.load_checkpoint()
        self.target_actor.load_checkpoint()
        self.critic_1.load_checkpoint()
        self.critic_2.load_checkpoint()
        self.target_critic_1.load_checkpoint()
        self.target_critic_2.load_checkpoint()