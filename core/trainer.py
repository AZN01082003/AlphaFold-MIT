"""
Training Pipeline for Drug Discovery RL Agent
Implements imitation learning + RL fine-tuning for hackathon constraints
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
import time
import json
import os
from collections import defaultdict, deque
from tqdm import tqdm

from core.agent import DrugDiscoveryAgent
from core.environment import DockingEnvironment
from core.encoder import create_encoders

class CurriculumManager:
    """
    Manages curriculum learning progression
    Gradually increases difficulty during training
    """
    
    def __init__(self, difficulty_levels: List[str], 
                 advancement_thresholds: Dict[str, float]):
        self.levels = difficulty_levels
        self.thresholds = advancement_thresholds
        self.current_level = 0
        self.performance_history = deque(maxlen=100)
    
    def should_advance(self, recent_performance: Dict[str, float]) -> bool:
        """Check if ready to advance to next difficulty level"""
        if self.current_level >= len(self.levels) - 1:
            return False
        
        self.performance_history.append(recent_performance)
        
        if len(self.performance_history) < 20:
            return False
        
        # Check if performance meets threshold
        avg_success_rate = np.mean([p['success_rate'] for p in self.performance_history])
        avg_reward = np.mean([p['avg_reward'] for p in self.performance_history])
        
        current_threshold = self.thresholds[self.levels[self.current_level]]
        
        if (avg_success_rate >= current_threshold['success_rate'] and
            avg_reward >= current_threshold['avg_reward']):
            return True
        
        return False
    
    def advance_level(self):
        """Advance to next difficulty level"""
        if self.current_level < len(self.levels) - 1:
            self.current_level += 1
            self.performance_history.clear()
            print(f" Advanced to level {self.current_level}: {self.levels[self.current_level]}")
    
    def get_current_level(self) -> str:
        return self.levels[self.current_level]

class ExpertDataGenerator:
    """
    Generates expert trajectories for imitation learning
    Uses heuristic docking strategies and known good poses
    """
    
    def __init__(self, environment: DockingEnvironment):
        self.env = environment
        self.expert_strategies = [
            self._gradient_descent_strategy,
            self._random_search_strategy,
            self._local_optimization_strategy
        ]
    
    def generate_expert_trajectories(self, num_trajectories: int = 100) -> List[Dict]:
        """Generate expert trajectories using heuristic strategies"""
        trajectories = []
        
        print(f" Generating {num_trajectories} expert trajectories...")
        
        for i in tqdm(range(num_trajectories)):
            # Choose random expert strategy
            strategy = np.random.choice(self.expert_strategies)
            
            # Generate trajectory
            trajectory = self._generate_single_trajectory(strategy)
            
            if trajectory['success']:
                trajectories.append(trajectory)
        
        print(f" Generated {len(trajectories)} successful expert trajectories")
        return trajectories
    
    def _generate_single_trajectory(self, strategy) -> Dict:
        """Generate single expert trajectory"""
        state, _ = self.env.reset()
        
        trajectory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'success': False,
            'final_score': 0.0
        }
        
        for step in range(self.env.max_steps):
            # Expert action selection
            action = strategy(state, step)
            
            # Environment step
            next_state, reward, terminated, truncated, info = self.env.step(action)
            
            # Store transition
            trajectory['states'].append(state)
            trajectory['actions'].append(action)
            trajectory['rewards'].append(reward)
            
            if terminated or truncated:
                trajectory['final_score'] = info.get('best_score', 0.0)
                trajectory['success'] = trajectory['final_score'] > 0.6
                break
            
            state = next_state
        
        return trajectory
    
    def _gradient_descent_strategy(self, state: np.ndarray, step: int) -> np.ndarray:
        """Heuristic gradient descent towards binding site"""
        current_pose = self.env.current_pose
        binding_center = self.env.current_complex.binding_site_center
        
        if binding_center is not None:
            # Move towards binding site center
            direction = binding_center - current_pose[:3]
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            # Scale movement based on distance
            distance = np.linalg.norm(binding_center - current_pose[:3])
            movement_scale = min(0.5, distance / 5.0)
            
            action = np.zeros(6)
            action[:3] = direction * movement_scale
            action[3:] = np.random.normal(0, 0.1, 3)  # Small random rotations
        else:
            # Random exploration if no binding site known
            action = np.random.normal(0, 0.3, 6)
        
        return np.clip(action, -1.0, 1.0)
    
    def _random_search_strategy(self, state: np.ndarray, step: int) -> np.ndarray:
        """Random search with bias towards small movements"""
        # Smaller movements in later steps
        scale = max(0.1, 0.5 - step * 0.02)
        action = np.random.normal(0, scale, 6)
        return np.clip(action, -1.0, 1.0)
    
    def _local_optimization_strategy(self, state: np.ndarray, step: int) -> np.ndarray:
        """Local optimization around current pose"""
        # Very small perturbations
        action = np.random.normal(0, 0.2, 6)
        return np.clip(action, -1.0, 1.0)

class DrugDiscoveryTrainer:
    """
    Main training pipeline for drug discovery RL agent
    Implements two-phase training: imitation learning + RL fine-tuning
    """
    
    def __init__(self, config, save_dir: str = "./results"):
        self.config = config
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Create encoders
        self.protein_encoder, self.ligand_encoder, self.state_encoder = create_encoders(config)
        
        # Create environment
        self.environment = DockingEnvironment(config, self.state_encoder)
        
        # Create agent
        self.agent = DrugDiscoveryAgent(
            state_dim=config.model.state_dim,
            action_dim=config.model.action_dim,
            hidden_dim=config.model.hidden_dim,
            actor_lr=config.model.actor_lr,
            critic_lr=config.model.critic_lr,
            gamma=config.training.gamma,
            device=config.model.device
        )
        
        # Training components
        self.expert_generator = ExpertDataGenerator(self.environment)
        self.curriculum = CurriculumManager(
            difficulty_levels=config.training.difficulty_levels,
            advancement_thresholds={
                'rigid_docking': {'success_rate': 0.7, 'avg_reward': 0.3},
                'flexible_ligand': {'success_rate': 0.6, 'avg_reward': 0.4},
                'pocket_flexibility': {'success_rate': 0.5, 'avg_reward': 0.5}
            }
        )
        
        # Training statistics
        self.training_stats = defaultdict(list)
        self.episode_stats = []
        
        print(f" Drug Discovery Trainer initialized")
        print(f"   Device: {config.model.device}")
        print(f"   Save directory: {save_dir}")
    
    def train(self, total_episodes: int = 500) -> Dict[str, Any]:
        """
        Complete training pipeline
        
        Args:
            total_episodes: Total number of training episodes
            
        Returns:
            Training results and statistics
        """
        print(" Starting Drug Discovery RL Training Pipeline")
        
        start_time = time.time()
        
        # Phase 1: Imitation Learning
        print("\n Phase 1: Imitation Learning")
        imitation_results = self._imitation_learning_phase()
        
        # Phase 2: RL Fine-tuning
        print(f"\n Phase 2: RL Fine-tuning ({total_episodes} episodes)")
        rl_results = self._rl_training_phase(total_episodes)
        
        # Phase 3: Final Evaluation
        print("\n Phase 3: Final Evaluation")
        evaluation_results = self._final_evaluation()
        
        total_time = time.time() - start_time
        
        # Compile final results
        final_results = {
            'imitation_learning': imitation_results,
            'rl_training': rl_results,
            'evaluation': evaluation_results,
            'training_time': total_time,
            'total_episodes': total_episodes,
            'final_performance': self._get_current_performance()
        }
        
        # Save results
        self._save_results(final_results)
        
        print(f"\n Training completed in {total_time:.1f} seconds")
        print(f"   Final success rate: {final_results['final_performance']['success_rate']:.3f}")
        
        return final_results
    
    def _imitation_learning_phase(self) -> Dict[str, Any]:
        """Phase 1: Learn from expert demonstrations"""
        # Generate expert trajectories
        expert_trajectories = self.expert_generator.generate_expert_trajectories(
            num_trajectories=self.config.training.imitation_epochs
        )
        
        if not expert_trajectories:
            print("  No expert trajectories generated, skipping imitation learning")
            return {'skipped': True}
        
        # Train on expert data
        imitation_losses = []
        
        print(" Training on expert demonstrations...")
        for epoch in tqdm(range(self.config.training.imitation_epochs)):
            epoch_loss = 0.0
            
            for trajectory in expert_trajectories:
                if len(trajectory['states']) == 0:
                    continue
                
                # Sample random step from trajectory
                step_idx = np.random.randint(len(trajectory['states']))
                
                state = torch.tensor(trajectory['states'][step_idx], dtype=torch.float32)
                expert_action = torch.tensor(trajectory['actions'][step_idx], dtype=torch.float32)
                
                # Agent prediction
                predicted_action = self.agent.select_action(state, add_noise=False)
                
                # Imitation loss (MSE)
                loss = torch.nn.functional.mse_loss(predicted_action, expert_action)
                epoch_loss += loss.item()
                
                # Backward pass
                self.agent.actor_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.actor.parameters(), 1.0)
                self.agent.actor_optimizer.step()
            
            avg_loss = epoch_loss / len(expert_trajectories)
            imitation_losses.append(avg_loss)
            
            if epoch % 10 == 0:
                print(f"   Epoch {epoch}: Imitation Loss = {avg_loss:.4f}")
        
        return {
            'expert_trajectories': len(expert_trajectories),
            'imitation_losses': imitation_losses,
            'final_loss': imitation_losses[-1] if imitation_losses else 0.0
        }
    
    def _rl_training_phase(self, num_episodes: int) -> Dict[str, Any]:
        """Phase 2: RL fine-tuning with environment interaction"""
        episode_rewards = []
        success_rates = []
        training_losses = []
        
        print(" Starting RL fine-tuning...")
        
        for episode in tqdm(range(num_episodes)):
            # Run episode
            episode_reward, episode_stats = self._run_episode()
            episode_rewards.append(episode_reward)
            
            # Store episode statistics
            self.episode_stats.append(episode_stats)
            
            # Update agent (if enough experience)
            if len(self.agent.replay_buffer) > 32:
                update_stats = self.agent.update(batch_size=32)
                if update_stats:
                    training_losses.append(update_stats.get('critic_loss', 0.0))
            
            # Calculate recent performance
            if episode % 20 == 0 and episode > 0:
                recent_episodes = self.episode_stats[-20:]
                performance = {
                    'success_rate': np.mean([ep['success'] for ep in recent_episodes]),
                    'avg_reward': np.mean([ep['total_reward'] for ep in recent_episodes])
                }
                success_rates.append(performance['success_rate'])
                
                # Check curriculum advancement
                if self.curriculum.should_advance(performance):
                    self.curriculum.advance_level()
                
                # Progress update
                if episode % 100 == 0:
                    print(f"   Episode {episode}: Success Rate = {performance['success_rate']:.3f}, "
                          f"Avg Reward = {performance['avg_reward']:.3f}")
        
        return {
            'episode_rewards': episode_rewards,
            'success_rates': success_rates,
            'training_losses': training_losses,
            'final_success_rate': success_rates[-1] if success_rates else 0.0,
            'curriculum_level': self.curriculum.get_current_level()
        }
    
    def _run_episode(self) -> Tuple[float, Dict[str, Any]]:
        """Run single training episode"""
        state, _ = self.environment.reset()
        episode_reward = 0.0
        step_count = 0
        
        while step_count < self.environment.max_steps:
            # Agent action selection
            state_tensor = torch.tensor(state, dtype=torch.float32)
            action = self.agent.select_action(state_tensor, add_noise=True)
            
            # Environment step
            next_state, reward, terminated, truncated, info = self.environment.step(
                action.detach().numpy()
            )
            
            # Store experience
            self.agent.store_experience(
                state=state_tensor,
                action=action,
                reward=reward,
                next_state=torch.tensor(next_state, dtype=torch.float32),
                done=terminated or truncated
            )
            
            episode_reward += reward
            step_count += 1
            
            if terminated or truncated:
                break
            
            state = next_state
        
        # Get episode statistics
        episode_stats = self.environment.get_episode_stats()
        episode_stats['total_reward'] = episode_reward
        
        return episode_reward, episode_stats
    
    def _final_evaluation(self) -> Dict[str, Any]:
        """Final evaluation on test episodes"""
        print(" Running final evaluation...")
        
        self.agent.set_training_mode(False)  # Evaluation mode
        
        eval_episodes = 20
        eval_rewards = []
        eval_success_count = 0
        
        for _ in range(eval_episodes):
            state, _ = self.environment.reset()
            episode_reward = 0.0
            
            for step in range(self.environment.max_steps):
                state_tensor = torch.tensor(state, dtype=torch.float32)
                action = self.agent.select_action(state_tensor, add_noise=False)  # No noise
                
                next_state, reward, terminated, truncated, info = self.environment.step(
                    action.detach().numpy()
                )
                
                episode_reward += reward
                
                if terminated or truncated:
                    if info.get('best_score', 0) > 0.6:
                        eval_success_count += 1
                    break
                
                state = next_state
            
            eval_rewards.append(episode_reward)
        
        self.agent.set_training_mode(True)  # Back to training mode
        
        return {
            'eval_episodes': eval_episodes,
            'avg_reward': np.mean(eval_rewards),
            'success_rate': eval_success_count / eval_episodes,
            'reward_std': np.std(eval_rewards)
        }
    
    def _get_current_performance(self) -> Dict[str, float]:
        """Get current performance metrics"""
        if not self.episode_stats:
            return {'success_rate': 0.0, 'avg_reward': 0.0}
        
        recent_episodes = self.episode_stats[-50:]  # Last 50 episodes
        
        return {
            'success_rate': np.mean([ep['success'] for ep in recent_episodes]),
            'avg_reward': np.mean([ep['total_reward'] for ep in recent_episodes]),
            'avg_steps': np.mean([ep['total_steps'] for ep in recent_episodes])
        }
    
    def _save_results(self, results: Dict[str, Any]):
        """Save training results and model"""
        # Save training results
        results_path = os.path.join(self.save_dir, 'training_results.json')
        with open(results_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = self._prepare_for_json(results)
            json.dump(json_results, f, indent=2)
        
        # Save model
        model_path = os.path.join(self.save_dir, 'drug_discovery_agent.pth')
        self.agent.save(model_path)
        
        # Save training plots
        self._create_training_plots()
        
        print(f" Results saved to {self.save_dir}")
    
    def _prepare_for_json(self, obj):
        """Prepare object for JSON serialization"""
        if isinstance(obj, dict):
            return {key: self._prepare_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._prepare_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        else:
            return obj
    
    def _create_training_plots(self):
        """Create training visualization plots"""
        if not self.episode_stats:
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        rewards = [ep['total_reward'] for ep in self.episode_stats]
        ax1.plot(rewards)
        ax1.set_title('Episode Rewards')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        
        # Success rate (rolling average)
        successes = [ep['success'] for ep in self.episode_stats]
        rolling_success = np.convolve(successes, np.ones(20)/20, mode='valid')
        ax2.plot(rolling_success)
        ax2.set_title('Success Rate (Rolling Average)')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Success Rate')
        
        # Episode lengths
        lengths = [ep['total_steps'] for ep in self.episode_stats]
        ax3.plot(lengths)
        ax3.set_title('Episode Lengths')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Steps')
        
        # Best scores
        scores = [ep['best_score'] for ep in self.episode_stats]
        ax4.plot(scores)
        ax4.set_title('Best Scores per Episode')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Best Score')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_plots.png'), dpi=150)
        plt.close()

# Quick test function
def test_trainer():
    """Test training pipeline"""
    print(" Testing Training Pipeline...")
    
    from config.config import config
    
    # Create trainer
    trainer = DrugDiscoveryTrainer(config, save_dir="./test_results")
    
    # Run short training
    results = trainer.train(total_episodes=10)
    
    print(f"Test results: {results['final_performance']}")
    print(" Trainer test completed!")

if __name__ == "__main__":
    test_trainer()