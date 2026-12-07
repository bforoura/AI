import numpy as np
import random
import time

# --- Q-Learning Simulation Class ---

class QLearningGrid:
    def __init__(self, grid_size=3):
        # Environment setup
        self.grid_size = grid_size
        self.num_states = grid_size * grid_size
        # State mapping: (row, col) to a single index (0 to 8)
        # Agent starts at (1,1) which is index 4. Target is (3,3) which is index 8.
        # Note: (r, c) here are 0-indexed for code, corresponding to user's 1-indexed (1,1) and (3,3)
        self.start_state_rc = (1, 1) # User's (2, 2) in 1-indexed (r, c)
        self.goal_state_rc = (2, 2) # User's (3, 3) in 1-indexed (r, c)
        
        # State Indices (0-indexed for code):
        self.start_state_idx = self._rc_to_idx(self.start_state_rc) # Index 4
        self.goal_state_idx = self._rc_to_idx(self.goal_state_rc) # Index 8

        # Actions: N (North/Up), S (South/Down), E (East/Right), W (West/Left)
        # We use 4 actions for standard grid movement.
        self.actions = ['N', 'S', 'E', 'W']
        self.num_actions = len(self.actions)

        # Initialize Q-Table (State x Action)
        # 9 states, 4 actions. Initialize to zeros.
        self.q_table = np.zeros((self.num_states, self.num_actions))

        # RL Parameters
        self.alpha = 0.1    # Learning Rate (how much the new information overrides the old)
        self.gamma = 0.9    # Discount Factor (importance of future rewards)
        self.epsilon = 1.0  # Exploration Rate (chance of taking a random action)
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995 # Epsilon decreases over episodes

        # Rewards
        self.rewards = {
            'goal': 10,     # Reaching the goal
            'move': -1,     # Cost of a normal step
            'wall': -5      # Penalty for hitting a boundary
        }

    # --- Utility Methods for State Conversion and Visualization ---

    def _idx_to_rc(self, state_idx):
        """Converts state index (0-8) to (row, col) tuple (0-2)."""
        r = state_idx // self.grid_size
        c = state_idx % self.grid_size
        return (r, c)

    def _rc_to_idx(self, rc_tuple):
        """Converts (row, col) tuple (0-2) to state index (0-8)."""
        r, c = rc_tuple
        return r * self.grid_size + c
    
    def _print_grid(self, current_idx):
        """Prints the 3x3 grid visualization."""
        grid_map = []
        for i in range(self.num_states):
            if i == current_idx:
                grid_map.append(' A ') # Agent
            elif i == self.goal_state_idx:
                grid_map.append(' G ') # Goal
            else:
                grid_map.append(' . ') # Empty space

        # Formatting the grid rows
        grid_str = ""
        for r in range(self.grid_size):
            start = r * self.grid_size
            end = start + self.grid_size
            grid_str += "|" + "|".join(grid_map[start:end]) + "|\n"
        
        print("  --- Grid Map ---")
        print(grid_str.strip()) # Remove trailing newline
        print("------------------")

    # --- Core Simulation Logic ---

    def get_next_state(self, current_idx, action_idx):
        """Calculates the next state based on action, handling boundaries."""
        r, c = self._idx_to_rc(current_idx)
        action = self.actions[action_idx]
        reward = self.rewards['move'] # Default reward

        # Proposed new coordinates
        new_r, new_c = r, c
        if action == 'N': new_r -= 1
        elif action == 'S': new_r += 1
        elif action == 'E': new_c += 1
        elif action == 'W': new_c -= 1

        # Check for boundaries
        if 0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size:
            next_idx = self._rc_to_idx((new_r, new_c))
        else:
            # Hit a wall, stay in the current state and apply penalty
            next_idx = current_idx
            reward = self.rewards['wall']

        # Check for goal
        if next_idx == self.goal_state_idx:
            reward = self.rewards['goal']

        return next_idx, reward

    def choose_action(self, state_idx):
        """Epsilon-greedy policy for action selection."""
        if random.uniform(0, 1) < self.epsilon:
            # Exploration: Choose a random action
            return random.randrange(self.num_actions)
        else:
            # Exploitation: Choose the action with the highest Q-value
            return np.argmax(self.q_table[state_idx, :])

    def run_q_learning(self, num_episodes=20, max_steps_per_episode=100):
        """Main training loop."""
        print(f"--- Q-Learning Simulation Setup (3x3 Grid) ---")
        print(f"Start State (R=2, C=2) -> Index {self.start_state_idx}")
        print(f"Goal State (R=3, C=3) -> Index {self.goal_state_idx}")
        print(f"Learning Rate (alpha): {self.alpha} | Discount Factor (gamma): {self.gamma}")
        print("-" * 50)

        for episode in range(num_episodes):
            current_state = self.start_state_idx
            total_reward = 0

            # Only print the step-by-step updates for the first episode
            print_updates = episode == 0

            if print_updates:
                print(f"\n>>> EPISODE {episode + 1} (Epsilon: {self.epsilon:.2f}) <<<")
                print("Grid Key: A=Agent, G=Goal (R=3, C=3)")
                print("\n--- Q-Learning Step Trace ---")
                print("Step | Action | S_Old(idx) | S_New(idx) | Reward | Q-Update (Old -> New)")
                print("------------------------------------------------------------------------")


            for step in range(max_steps_per_episode):
                
                if print_updates:
                    # Print grid before action is chosen
                    print(f"\n[STEP {step+1}] Agent's position:")
                    self._print_grid(current_state)

                # 1. Choose action using epsilon-greedy policy
                action_idx = self.choose_action(current_state)
                action_str = self.actions[action_idx]

                # 2. Take action and observe next state and reward
                next_state, reward = self.get_next_state(current_state, action_idx)

                # 3. Q-Table Update
                old_q_value = self.q_table[current_state, action_idx]
                
                # Calculate the maximum Q-value for the next state (S')
                max_future_q = np.max(self.q_table[next_state, :])

                # The Q-Learning Update Rule:
                new_q_value = (1 - self.alpha) * old_q_value + \
                              self.alpha * (reward + self.gamma * max_future_q)

                self.q_table[current_state, action_idx] = new_q_value
                total_reward += reward

                if print_updates:
                    # Print the single-line trace
                    print(f"{step+1:4} | {action_str:6} | {current_state:10} | {next_state:10} | {reward:6.1f} | {old_q_value:6.2f} -> {new_q_value:6.2f}")


                if next_state == self.goal_state_idx:
                    if print_updates:
                        print(f"\nGoal Reached! Total Reward for Episode {episode + 1}: {total_reward:.1f}")
                    break

                # Move to the next state
                current_state = next_state
            
            # Epsilon decay (less exploration over time)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            if episode == 0:
                print("-" * 50)
                print("\n--- End of First Episode Trace ---")
                print("Further episodes train the agent without printing every step.")
                print("-" * 50)


        print(f"\n--- Training Complete after {num_episodes} Episodes ---")
        print("Final Learned Q-Table (State Index 0-8 vs Action Index 0-3):")
        
        # Print the final Q-table with headers
        print("S | R,C | N(0) | S(1) | E(2) | W(3) | Best Action")
        print("-" * 50)
        for i in range(self.num_states):
            r, c = self._idx_to_rc(i)
            # Convert 0-indexed r,c back to 1-indexed for display
            display_r, display_c = r + 1, c + 1 
            
            best_action_idx = np.argmax(self.q_table[i, :])
            best_action = self.actions[best_action_idx]
            
            q_values = ' | '.join(f'{q:4.2f}' for q in self.q_table[i, :])
            print(f"{i} | {display_r},{display_c} | {q_values} | {best_action}")
        print("-" * 50)
        print("S = State Index | R,C = (Row, Col) 1-indexed | N, S, E, W are the actions.")

# --- Execution ---
if __name__ == '__main__':
    # Initialize and run the simulation
    agent = QLearningGrid()
    agent.run_q_learning(num_episodes=200) # Run for 200 episodes to see good convergence