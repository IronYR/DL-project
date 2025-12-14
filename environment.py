import numpy as np
import gymnasium as gym
from gymnasium import spaces

class BackscatterNOMAEnv(gym.Env):
    """
    Custom Gym environment for the NOMA Backscatter network.
    This class simulates the behavior of a backscatter communication network
    with Non-Orthogonal Multiple Access (NOMA)
    It models the energy harvesting, battery dynamics, and data rate calculations
    for a pair of Backscatter Nodes (BNs).
    """
    def __init__(self, K=1, is_linear_model=False):
        super(BackscatterNOMAEnv, self).__init__()
        self.K = K
        self.is_linear_model = is_linear_model

        # --- Environment Parameters ---
        self.B_max = 0.1  # Maximum battery capacity (Joules)
        self.d_near = 2.0  # Distance for the near device
        self.d_far = 4.0   # Distance for the far device
        self.T = 1.0  # Duration of a time slot
        self.P_cw = 1.0  # Power of the CW source (Watts)
        self.P_circuit = 0.001 # Power consumption of the circuit (Watts)

        # Non-linear EH model parameters from reference
        self.M = 0.02  # Maximum harvested energy at saturation (Theta in reference)
        self.a = 5000  # Circuit parameter 'a'
        self.b = 0.0001 # Circuit parameter 'b'

        self.eta = 0.7  # Energy harvesting efficiency for the linear model

        # Channel fading and path loss
        self.alpha_path_loss = 2.0  # Path loss exponent (from reference)
        self.beta_fading = 1.0  # Rayleigh fading parameter (scale)

        # Noise Power Calculation from reference
        BW = 1e5  # 100kHz bandwidth
        sigma2_dbm = -174 + 10 * np.log10(BW) + 3  # Thermal noise + 3dB noise figure
        self.noise_power = 10 ** ((sigma2_dbm - 30) / 10)

        # State and action space
        # State: [h_near, g_near, h_far, g_far, E_near, E_far] for each of K pairs
        # Action: [rho_near, rho_far, alpha_noma] for each of K pairs
        self.observation_space = spaces.Box(low=0, high=1, shape=(6 * K,), dtype=np.float32)
        self.action_space = spaces.Box(low=np.array([0.0, 0.0, 0.0] * K), high=np.array([1.0, 1.0, 1.0] * K), dtype=np.float32)

        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        initial_state = []
        for _ in range(self.K):
            # Initial battery levels are at maximum
            E_near_initial = self.B_max
            E_far_initial = self.B_max

            # Generate initial channel conditions
            h_near, g_near = self._generate_channels(self.d_near)
            h_far, g_far = self._generate_channels(self.d_far)
            
            initial_state.extend([h_near, g_near, h_far, g_far, E_near_initial, E_far_initial])

        self.state = np.array(initial_state, dtype=np.float32)
        
        self.steps_beyond_done = None
        
        return self.state, {}

    def step(self, action):
        assert self.action_space.contains(action), f"{action} ({type(action)}) invalid"
        """
        Executes one time step in the environment.
        """
        total_rate = 0
        total_harvested_energy = 0
        next_state_parts = []

        for k in range(self.K):
            # 1. Decode Action and State for the k-th pair
            start_idx_action = k * 3
            rho_near, rho_far, alpha_noma = action[start_idx_action : start_idx_action + 3]

            start_idx_state = k * 6
            h_near, g_near, h_far, g_far, E_near, E_far = self.state[start_idx_state : start_idx_state + 6]

            # --- Energy Causality Check ---
            sensing_energy = self.P_circuit * self.T
            energy_outage_near = E_near < sensing_energy
            energy_outage_far = E_far < sensing_energy

            # --- Energy Harvesting ---
            P_in_near = self.P_cw * h_near
            P_in_far = self.P_cw * h_far

            if self.is_linear_model:
                EH_near = self._harvest_energy_linear(P_in_near) * (1 - rho_near)
                EH_far = self._harvest_energy_linear(P_in_far) * (1 - rho_far)
            else:
                EH_near = self._harvest_energy_nl(P_in_near) * (1 - rho_near)
                EH_far = self._harvest_energy_nl(P_in_far) * (1 - rho_far)
            
            total_harvested_energy += EH_near + EH_far

            # --- Battery Update ---
            E_near_next = min(self.B_max, max(0, E_near - sensing_energy) + EH_near)
            E_far_next = min(self.B_max, max(0, E_far - sensing_energy) + EH_far)

            # --- NOMA-based Backscatter Communication ---
            h_tilde_near_sq = (h_near * g_near)**2
            h_tilde_far_sq = (h_far * g_far)**2

            sinr_far = (self.P_cw * rho_far * alpha_noma * h_tilde_far_sq) / \
                       (self.P_cw * rho_near * (1 - alpha_noma) * h_tilde_near_sq + self.noise_power)
            sinr_near = (self.P_cw * rho_near * (1 - alpha_noma) * h_tilde_near_sq) / self.noise_power

            # --- Rate and Reward Calculation for the k-th pair ---
            rate_far = np.log2(1 + sinr_far)
            rate_near = np.log2(1 + sinr_near)
            pair_rate = rate_far + rate_near
            
            if energy_outage_near or energy_outage_far:
                pair_rate *= 0.1
            
            if np.isnan(pair_rate) or np.isinf(pair_rate):
                pair_rate = 0
            
            total_rate += pair_rate

            # --- State Transition for the k-th pair ---
            h_near_next, g_near_next = self._generate_channels(self.d_near)
            h_far_next, g_far_next = self._generate_channels(self.d_far)
            next_state_parts.extend([h_near_next, g_near_next, h_far_next, g_far_next, E_near_next, E_far_next])

        # --- Finalize reward and next state ---
        reward = total_rate
        self.state = np.array(next_state_parts, dtype=np.float32)

        terminated = False
        truncated = False # Managed by the training loop's max_steps

        return self.state, reward, terminated, truncated, {"harvested_energy": total_harvested_energy}

    def _generate_channels(self, distance):
        # Rayleigh fading channel gain
        fading_h = np.random.rayleigh(self.beta_fading)
        fading_g = np.random.rayleigh(self.beta_fading)
        
        # Path loss
        path_loss = (distance)**(-self.alpha_path_loss)
        
        # Total channel gain (path loss * fading)
        h = path_loss * fading_h
        g = path_loss * fading_g
        return h, g

    def _harvest_energy_nl(self, P_in):
        """
        Computes the harvested energy using a non-linear, sigmoidal model.
        This model is more realistic, accounting for saturation effects in the
        energy harvesting circuit.
        """
        with np.errstate(over='ignore', invalid='ignore'):
            # The sigmoid function can cause overflow with large inputs.
            # We handle this by checking for infinity after the exponentiation.
            exp_aP = np.exp(self.a * P_in)
            if np.isinf(exp_aP):
                harvested_power = self.M
            else:
                exp_ab = np.exp(self.a * self.b)
                num = self.M * (exp_aP - 1)
                den = exp_aP + exp_ab
                harvested_power = num / den
                if np.isnan(harvested_power):
                    harvested_power = self.M

        return harvested_power * self.T

    def _harvest_energy_linear(self, P_in):
        """
        Linear energy harvesting model.
        """
        return self.eta * self.T * P_in

    def render(self, mode='human'):
        pass

    def close(self):
        pass
