import numpy as np

class RecurrentReplayBuffer:
    def __init__(self, max_size, state_dim, action_dim, sequence_length=10):
        self.mem_size = max_size
        self.mem_cntr = 0
        self.sequence_length = sequence_length
        
        self.state_memory = np.zeros((self.mem_size, state_dim))
        self.action_memory = np.zeros((self.mem_size, action_dim))
        self.reward_memory = np.zeros(self.mem_size)
        self.new_state_memory = np.zeros((self.mem_size, state_dim))
        self.terminal_memory = np.zeros(self.mem_size, dtype=np.bool_)
        self.episode_indices = []  # Track episode boundaries
        self.current_episode = []  # Track current episode
        
    def store_transition(self, state, action, reward, state_, done):
        index = self.mem_cntr % self.mem_size
        
        self.state_memory[index] = state
        self.action_memory[index] = action
        
        # Handle different reward formats
        if isinstance(reward, (list, np.ndarray)):
            self.reward_memory[index] = reward[0]
        else:
            self.reward_memory[index] = reward
            
        self.new_state_memory[index] = state_
        self.terminal_memory[index] = done
        
        # Track episode
        self.current_episode.append(index)
        
        # If episode ends, store episode indices
        if done:
            self.episode_indices.append(self.current_episode)
            self.current_episode = []

        self.mem_cntr += 1
        
    def sample_sequences(self, batch_size):
        max_mem = min(self.mem_cntr, self.mem_size)
        
        # Get valid episodes (those with at least sequence_length transitions)
        valid_episodes = [ep for ep in self.episode_indices if len(ep) >= self.sequence_length]
        
        if not valid_episodes:
            # If no valid episodes, sample random sequences
            batch = np.random.choice(max_mem, batch_size)
            sequences = [np.arange(i, i + self.sequence_length) % max_mem 
                        for i in batch if i + self.sequence_length <= max_mem]
            
            if not sequences:
                # If still no valid sequences, return empty arrays
                return (np.empty((0, self.sequence_length, self.state_memory.shape[1])),
                        np.empty((0, self.sequence_length, self.action_memory.shape[1])),
                        np.empty((0, self.sequence_length)),
                        np.empty((0, self.sequence_length, self.new_state_memory.shape[1])),
                        np.empty((0, self.sequence_length)))
        else:
            # Sample episodes and extract sequences
            episode_indices = np.random.choice(len(valid_episodes), batch_size)
            sequences = []
            
            for idx in episode_indices:
                episode = valid_episodes[idx]
                if len(episode) >= self.sequence_length:
                    start = np.random.randint(0, len(episode) - self.sequence_length + 1)
                    sequences.append(episode[start:start + self.sequence_length])
        
        # Extract batch data
        states = np.array([self.state_memory[seq] for seq in sequences])
        actions = np.array([self.action_memory[seq] for seq in sequences])
        rewards = np.array([self.reward_memory[seq] for seq in sequences])
        states_ = np.array([self.new_state_memory[seq] for seq in sequences])
        dones = np.array([self.terminal_memory[seq] for seq in sequences])
        
        return states, actions, rewards, states_, dones 