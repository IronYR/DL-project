import gymnasium as gym
import numpy as np
from models.td3_torch import Agent as TD3Agent
from models.ddpg_torch import Agent as DDPGAgent
from models.sac_torch import SAC as SACAgent
from models.PPO import PPO
from models.PER_DDPG import DDPG as PER_DDPGAgent
from models.CER_DDPG import CER_DDPG as CER_DDPGAgent
from models.RSAC import RSAC as RSACAgent
from models.A3C import A3C_Continuous as A3CAgent
from environment import BackscatterNOMAEnv
import matplotlib.pyplot as plt
import os
import argparse
import pandas as pd
from models.buffers.PER_buffer import PrioritizedReplayBuffer
from models.buffers.CER_Buffer import CompositeReplayBuffer as CombinedReplayBuffer

def plot_learning_curve(x, scores, figure_file, title='Running average of previous 100 scores'):
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i-100):(i+1)])
    plt.figure()
    plt.plot(x, running_avg)
    plt.title(title)
    plt.xlabel('Episode')
    plt.ylabel('Average Score')
    plt.savefig(figure_file)
    plt.close()

def plot_all_algorithms_comparison(all_scores, figure_file, title):
    plt.figure(figsize=(12, 8))
    x = None
    for agent_name, scores in all_scores.items():
        if not scores:
            continue
        if x is None:
            x = [i + 1 for i in range(len(scores))]
        running_avg = np.zeros(len(scores))
        for i in range(len(running_avg)):
            running_avg[i] = np.mean(scores[max(0, i - 100):(i + 1)])
        plt.plot(x, running_avg, label=agent_name)

    plt.title(title)
    plt.xlabel('Episode')
    plt.ylabel('Average Data Rate (bps)')
    plt.legend()
    plt.grid(True)
    plt.savefig(figure_file)
    plt.close()

def save_results_to_csv(agent_name, model_type, data_type, scores, energy_history=None):
    """
    Save results to CSV with naming structure: {algo}_{linear|non_linear}_{data_type}.csv
    
    Args:
        agent_name: Name of the algorithm (e.g., 'td3', 'ddpg', etc.)
        model_type: 'linear' or 'non_linear'
        data_type: 'sum_rate' or 'harvested_energy' 
        scores: List of episode scores/data rates
        energy_history: List of energy harvesting values (optional)
    """
    if not os.path.exists('results'):
        os.makedirs('results')
    
    # Create filename based on requested naming structure
    filename = f"{agent_name}_{model_type}_{data_type}.csv"
    filepath = os.path.join('results', filename)
    
    # Create DataFrame
    if data_type == 'sum_rate':
        df = pd.DataFrame({
            'episode': range(1, len(scores) + 1),
            'sum_rate_per_step': scores,  # This is already the average per step
            'cumulative_avg': [np.mean(scores[:i+1]) for i in range(len(scores))],
            'running_avg_100': [np.mean(scores[max(0, i-99):i+1]) for i in range(len(scores))]
        })
    elif data_type == 'harvested_energy' and energy_history is not None:
        df = pd.DataFrame({
            'episode': range(1, len(energy_history) + 1),
            'total_harvested_energy': energy_history,
            'avg_energy_per_step': [e/100 for e in energy_history],  # Divide by 100 steps per episode
            'cumulative_avg': [np.mean(energy_history[:i+1]) for i in range(len(energy_history))],
            'running_avg_100': [np.mean(energy_history[max(0, i-99):i+1]) for i in range(len(energy_history))]
        })
    
    # Save to CSV
    df.to_csv(filepath, index=False)
    print(f"Results saved to: {filepath}")


def plot_all_algorithms_energy(all_energy, figure_file, title):
    plt.figure(figsize=(12, 8))
    x = None
    for agent_name, energy_hist in all_energy.items():
        if not energy_hist:
            continue
        if x is None:
            x = [i + 1 for i in range(len(energy_hist))]
        plt.plot(x, energy_hist, label=agent_name)

    plt.title(title)
    plt.xlabel('Episode')
    plt.ylabel('Total Harvested Energy (J)')
    plt.legend()
    plt.grid(True)
    plt.savefig(figure_file)
    plt.close()

def plot_combined_performance(all_scores, figure_file, title):
    plt.figure(figsize=(15, 10))
    
    # Combine linear and non-linear scores for each agent
    for agent_name in all_scores['linear']:
        linear_scores = all_scores['linear'][agent_name]
        nonlinear_scores = all_scores['nonlinear'][agent_name]
        
        if not linear_scores or not nonlinear_scores:
            continue
            
        x = [i + 1 for i in range(len(linear_scores))]
        
        # Calculate running average
        linear_avg = np.zeros(len(linear_scores))
        nonlinear_avg = np.zeros(len(nonlinear_scores))
        for i in range(len(x)):
            linear_avg[i] = np.mean(linear_scores[max(0, i - 100):(i + 1)])
            nonlinear_avg[i] = np.mean(nonlinear_scores[max(0, i - 100):(i + 1)])
            
        plt.plot(x, linear_avg, label=f'{agent_name} (Linear)')
        plt.plot(x, nonlinear_avg, label=f'{agent_name} (Non-Linear)', linestyle='--')

    plt.title(title)
    plt.xlabel('Episode')
    plt.ylabel('Average Data Rate (bps)')
    plt.legend()
    plt.grid(True)
    plt.savefig(figure_file)
    plt.close()


def run_experiment(agent_name, use_linear_model, n_episodes=500, max_steps_per_episode=100):
    env = BackscatterNOMAEnv(K=1, is_linear_model=use_linear_model)
    
    # Agent initialization based on agent_name
    if agent_name == 'td3':
        agent = TD3Agent(alpha=0.001, beta=0.001,
                         input_dims=env.observation_space.shape,
                         tau=0.005,
                         a_max=env.action_space.high[0],
                         batch_size=256,
                         n_actions=env.action_space.shape[0])
    elif agent_name == 'ddpg':
        agent = DDPGAgent(alpha=0.001, beta=0.001,
                          input_dims=env.observation_space.shape,
                          tau=0.005,
                          a_max=env.action_space.high[0],
                          batch_size=256,
                          n_actions=env.action_space.shape[0])
    elif agent_name == 'sac':
        agent = SACAgent(state_dim=env.observation_space.shape,
                         action_dim=env.action_space.shape[0],
                         max_action=env.action_space.high[0])
    elif agent_name == 'per-ddpg':
        agent = PER_DDPGAgent(s_dim=env.observation_space.shape[0],
                              a_dim=env.action_space.shape[0],
                              a_max=env.action_space.high[0],
                              batch_size=256)
        # PER-DDPG requires a special buffer
        replay_buffer = PrioritizedReplayBuffer(size=1000000, alpha=0.6)
    elif agent_name == 'cer-ddpg':
        agent = CER_DDPGAgent(s_dim=env.observation_space.shape[0],
                              a_dim=env.action_space.shape[0],
                              a_max=env.action_space.high[0],
                              eeta=0.1,
                              batch_size=256) # eeta is a hyperparameter for CER
        # CER-DDPG requires a special buffer
        replay_buffer = CombinedReplayBuffer(size=1000000)
    elif agent_name == 'rsac':
        agent = RSACAgent(state_dim=env.observation_space.shape[0],
                          action_dim=env.action_space.shape[0],
                          max_action=env.action_space.high[0])
    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    score_history = []
    energy_history = []
    
    model_name = "Linear" if use_linear_model else "Non-Linear"
    print(f"--- Starting training for {agent_name.upper()} with {model_name} EH Model ---")

    for i in range(n_episodes):
        observation, info = env.reset()
        if agent_name == 'rsac':
            agent.reset_hidden_states()
        terminated = False
        truncated = False
        score = 0
        total_energy = 0
        step_count = 0
        
        while not (terminated or truncated) and step_count < max_steps_per_episode:
            if agent_name in ['td3', 'ddpg']:
                action = agent.choose_action(observation)
            elif agent_name == 'sac':
                action = agent.choose_action(observation, evaluate=False)
            elif agent_name in ['per-ddpg', 'cer-ddpg']:
                action = agent.get_action(observation)
            elif agent_name == 'rsac':
                action = agent.choose_action(observation)

            observation_, reward, terminated, truncated, info = env.step(action)
            
            if agent_name in ['td3', 'ddpg', 'sac', 'rsac']:
                agent.remember(observation, action, reward, observation_, terminated or truncated)
            elif agent_name == 'per-ddpg':
                replay_buffer.add(observation, action, reward, observation_, terminated or truncated)
            elif agent_name == 'cer-ddpg':
                replay_buffer.add(observation, action, reward, observation_, terminated or truncated)

            if agent_name in ['per-ddpg', 'cer-ddpg']:
                 # Start training only when the buffer has enough samples
                 if len(replay_buffer) > agent.batch_size:
                    if agent_name == 'per-ddpg':
                        agent.train(replay_buffer, prioritized=True, beta_value=0.4, epsilon=0.01)
                    elif agent_name == 'cer-ddpg':
                        agent.train(replay_buffer, prioritized=True, beta_value=0.4, epsilon=0.01, alpha=0.6)
            else:
                agent.learn()
            
            score += reward
            total_energy += info.get('harvested_energy', 0)
            observation = observation_
            step_count += 1

        # Calculate average sum rate per step (fix the accumulated sum rate issue)
        avg_sum_rate_per_step = score / max_steps_per_episode
        avg_energy_per_step = total_energy / max_steps_per_episode
        
        score_history.append(avg_sum_rate_per_step)
        energy_history.append(total_energy)  # Keep total energy per episode
        avg_score = np.mean(score_history[-100:])

        print(f'Agent: {agent_name.upper()}, Model: {model_name}, Episode: {i}, Sum Rate/Step: {avg_sum_rate_per_step:.3f}, Avg Sum Rate/Step: {avg_score:.3f}')
    
    # Save results to CSV
    model_type = "linear" if use_linear_model else "non_linear"
    save_results_to_csv(agent_name, model_type, 'sum_rate', score_history)
    save_results_to_csv(agent_name, model_type, 'harvested_energy', score_history, energy_history)
    
    return score_history, energy_history


def run_ppo_experiment(use_linear_model, n_episodes=500, max_steps_per_episode=100):
    env = BackscatterNOMAEnv(K=1, is_linear_model=use_linear_model)
    
    # PPO specific parameters
    has_continuous_action_space = True
    action_std_init = 0.6
    
    agent = PPO(state_dim=env.observation_space.shape[0],
                action_dim=env.action_space.shape[0],
                lr_actor=0.0003,
                lr_critic=0.001,
                gamma=0.99,
                K_epochs=80,
                eps_clip=0.2,
                has_continuous_action_space=has_continuous_action_space,
                action_std_init=action_std_init)

    score_history = []
    energy_history = []
    
    model_name = "PPO Linear" if use_linear_model else "PPO Non-Linear"
    print(f"--- Starting training for {model_name} EH Model ---")

    time_step = 0
    update_timestep = max_steps_per_episode * 4

    for i in range(n_episodes):
        observation, info = env.reset()
        terminated = False
        truncated = False
        score = 0
        total_energy = 0
        step_count = 0
        
        while not (terminated or truncated) and step_count < max_steps_per_episode:
            action = agent.select_action(observation)
            observation_, reward, terminated, truncated, info = env.step(action)
            
            agent.buffer.rewards.append(reward)
            agent.buffer.is_terminals.append(terminated or truncated)

            time_step += 1
            if time_step % update_timestep == 0:
                agent.update()
                time_step = 0

            score += reward
            total_energy += info.get('harvested_energy', 0)
            observation = observation_
            step_count += 1

        # Calculate average sum rate per step (fix the accumulated sum rate issue)
        avg_sum_rate_per_step = score / max_steps_per_episode
        avg_energy_per_step = total_energy / max_steps_per_episode
        
        score_history.append(avg_sum_rate_per_step)
        energy_history.append(total_energy)  # Keep total energy per episode
        avg_score = np.mean(score_history[-100:])

        print(f'Model: {model_name}, Episode: {i}, Sum Rate/Step: {avg_sum_rate_per_step:.3f}, Avg Sum Rate/Step: {avg_score:.3f}')
    
    # Save results to CSV
    model_type = "linear" if use_linear_model else "non_linear"
    save_results_to_csv('ppo', model_type, 'sum_rate', score_history)
    save_results_to_csv('ppo', model_type, 'harvested_energy', score_history, energy_history)
    
    return score_history, energy_history

def run_a3c_experiment(use_linear_model, n_episodes=500, max_steps_per_episode=100):
    def env_creator():
        return BackscatterNOMAEnv(K=1, is_linear_model=use_linear_model)

    env = env_creator()
    agent = A3CAgent(state_dim=env.observation_space.shape[0],
                     action_dim=env.action_space.shape[0],
                     max_action=env.action_space.high[0],
                     max_episodes=n_episodes)

    score_history = []
    energy_history = []
    
    model_name = "A3C Linear" if use_linear_model else "A3C Non-Linear"
    print(f"--- Starting training for {model_name} EH Model ---")

    agent.train(env_creator) # Starts worker processes

    for i in range(n_episodes):
        observation, info = env.reset()
        terminated = False
        truncated = False
        score = 0
        total_energy = 0
        step_count = 0
        
        while not (terminated or truncated) and step_count < max_steps_per_episode:
            action = agent.choose_action(observation)
            observation_, reward, terminated, truncated, info = env.step(action)
            
            # In A3C, learning is handled by worker processes.
            # The main process can just run episodes for evaluation.
            
            score += reward
            total_energy += info.get('harvested_energy', 0)
            observation = observation_
            step_count += 1

        # Calculate average sum rate per step (fix the accumulated sum rate issue)
        avg_sum_rate_per_step = score / max_steps_per_episode
        avg_energy_per_step = total_energy / max_steps_per_episode
        
        score_history.append(avg_sum_rate_per_step)
        energy_history.append(total_energy)  # Keep total energy per episode
        avg_score = np.mean(score_history[-100:])

        print(f'Model: {model_name}, Episode: {i}, Sum Rate/Step: {avg_sum_rate_per_step:.3f}, Avg Sum Rate/Step: {avg_score:.3f}')

    # Save results to CSV
    model_type = "linear" if use_linear_model else "non_linear"
    save_results_to_csv('a3c', model_type, 'sum_rate', score_history)
    save_results_to_csv('a3c', model_type, 'harvested_energy', score_history, energy_history)

    return score_history, energy_history


if __name__ == '__main__':
    if not os.path.exists('plots'):
        os.makedirs('plots')
    if not os.path.exists('results'):
        os.makedirs('results')

    n_episodes = 80
    agents_to_run = ['td3', 'ddpg', 'sac', 'ppo', 'per-ddpg', 'cer-ddpg', 'rsac']
    # agents_to_run = ['per-ddpg', 'cer-ddpg', 'rsac', 'a3c']

    all_linear_scores = {}
    all_nonlinear_scores = {}
    all_linear_energy = {}
    all_nonlinear_energy = {}

    for agent_name in agents_to_run:
        print(f"--- Running experiments for {agent_name.upper()} ---")
        if agent_name == 'ppo':
            nonlinear_scores, nonlinear_energy = run_ppo_experiment(use_linear_model=False, n_episodes=n_episodes)
            linear_scores, linear_energy = run_ppo_experiment(use_linear_model=True, n_episodes=n_episodes)
        elif agent_name == 'a3c':
            nonlinear_scores, nonlinear_energy = run_a3c_experiment(use_linear_model=False, n_episodes=n_episodes)
            linear_scores, linear_energy = run_a3c_experiment(use_linear_model=True, n_episodes=n_episodes)
        else:
            nonlinear_scores, nonlinear_energy = run_experiment(agent_name=agent_name, use_linear_model=False, n_episodes=n_episodes)
            linear_scores, linear_energy = run_experiment(agent_name=agent_name, use_linear_model=True, n_episodes=n_episodes)
        
        all_nonlinear_scores[agent_name.upper()] = nonlinear_scores
        all_linear_scores[agent_name.upper()] = linear_scores
        all_nonlinear_energy[agent_name.upper()] = nonlinear_energy
        all_linear_energy[agent_name.upper()] = linear_energy

    # Plotting combined comparisons
    plot_all_algorithms_comparison(all_nonlinear_scores, 'plots/all_agents_data_rate_nonlinear.png', 'Data Rate Comparison (Non-Linear EH Model)')
    plot_all_algorithms_comparison(all_linear_scores, 'plots/all_agents_data_rate_linear.png', 'Data Rate Comparison (Linear EH Model)')
    
    plot_all_algorithms_energy(all_nonlinear_energy, 'plots/all_agents_energy_nonlinear.png', 'Harvested Energy Comparison (Non-Linear EH Model)')
    plot_all_algorithms_energy(all_linear_energy, 'plots/all_agents_energy_linear.png', 'Harvested Energy Comparison (Linear EH Model)')

    # Plot combined performance in a single graph
    plot_combined_performance({'linear': all_linear_scores, 'nonlinear': all_nonlinear_scores}, 
                              'plots/all_agents_combined_performance.png', 
                              'Combined Performance of All Algorithms')

    print("\nAll experiments finished. Combined plots saved to 'plots/' directory.")
