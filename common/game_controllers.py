import common.game_constants as game_constants
import common.game_state as game_state
import pygame
from tqdm import tqdm 
import math
import random
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class KeyboardController:
    def GetAction(self, state:game_state.GameState) -> game_state.GameActions:
        keys = pygame.key.get_pressed()
        action = game_state.GameActions.No_action
        if keys[pygame.K_LEFT]:
            action = game_state.GameActions.Left
        if keys[pygame.K_RIGHT]:
            action = game_state.GameActions.Right
        if keys[pygame.K_UP]:
            action = game_state.GameActions.Up
        if keys[pygame.K_DOWN]:
            action = game_state.GameActions.Down
        return action
### ------- You can make changes to this file from below this line --------------


#### Simple but effective neural network
class QNetwork(nn.Module):
    def __init__(self, state_dims, action_dims):
        super().__init__()
        self.fc1 = nn.Linear(state_dims, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dims)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class AIController:
    def __init__(self) -> None:
        # Simple state: player pos, goal pos, velocity, nearest enemy
        self.state_dims = 12
        self.action_dims = 5
        
        self.deep_q_learning_model = QNetwork(self.state_dims, self.action_dims)
        self.target_model = QNetwork(self.state_dims, self.action_dims)
        self.target_model.load_state_dict(self.deep_q_learning_model.state_dict())
        
        self.learning_rate = 0.001
        self.optimizer = torch.optim.Adam(self.deep_q_learning_model.parameters(), lr=self.learning_rate)
        
        self.memory = []
        self.memory_size = 5000
        self.batch_size = 64
        self.gamma = 0.95
    
    def get_features(self, state):
        """Simple, effective features"""
        player = state.PlayerEntity.entity
        goal = state.GoalLocation
        
        # Centers
        px = (player.x + player.width / 2) / game_constants.GAME_WIDTH
        py = (player.y + player.height / 2) / game_constants.GAME_HEIGHT
        gx = (goal.x + goal.width / 2) / game_constants.GAME_WIDTH
        gy = (goal.y + goal.height / 2) / game_constants.GAME_HEIGHT
        
        # Direction to goal
        dx = gx - px
        dy = gy - py
        dist = math.sqrt(dx**2 + dy**2)
        
        # Velocity
        vx = state.PlayerEntity.velocity.x / 10.0
        vy = state.PlayerEntity.velocity.y / 10.0
        
        # Closest enemy
        min_enemy_dist = 1.0
        enemy_dx = 0.0
        enemy_dy = 0.0
        
        if state.EnemyCollection:
            for enemy in state.EnemyCollection:
                ex = (enemy.entity.x + enemy.entity.width / 2) / game_constants.GAME_WIDTH
                ey = (enemy.entity.y + enemy.entity.height / 2) / game_constants.GAME_HEIGHT
                edx = ex - px
                edy = ey - py
                edist = math.sqrt(edx**2 + edy**2)
                if edist < min_enemy_dist:
                    min_enemy_dist = edist
                    enemy_dx = edx
                    enemy_dy = edy
        
        return [px, py, gx, gy, dx, dy, dist, vx, vy, enemy_dx, enemy_dy, min_enemy_dist]

    def GetAction(self, state):
        with torch.no_grad():
            features = self.get_features(state)
            input_state = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            q_values = self.deep_q_learning_model(input_state)
            return game_state.GameActions(torch.argmax(q_values).item())

    def remember(self, state, action, next_state, reward, done):
        if len(self.memory) >= self.memory_size:
            self.memory.pop(0)
        self.memory.append((state, action, next_state, reward, done))
    
    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0
        
        batch = random.sample(self.memory, self.batch_size)
        
        states = torch.tensor([self.get_features(s[0]) for s in batch], dtype=torch.float32)
        actions = torch.tensor([s[1] for s in batch], dtype=torch.long)
        next_states = torch.tensor([self.get_features(s[2]) for s in batch], dtype=torch.float32)
        rewards = torch.tensor([s[3] for s in batch], dtype=torch.float32)
        dones = torch.tensor([s[4] for s in batch], dtype=torch.float32)
        
        current_q = self.deep_q_learning_model(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        with torch.no_grad():
            next_q = self.target_model(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)
        
        loss = F.mse_loss(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.deep_q_learning_model.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()

    def TrainModel(self):
        print("🚀 Fast training mode - this will only take 1-2 minutes!\n")
        
        state = game_state.GameState()
        episodes = 5000  # Much faster!
        
        goals_reached = 0
        crashes = 0
        
        for episode in range(episodes):
            current_state = deepcopy(state)
            episode_reward = 0
            steps = 0
            done = False
            
            # Fast epsilon decay
            epsilon = max(0.01, 0.5 * (1 - episode / 3000))
            
            while not done and steps < 150:
                steps += 1
                
                # Smart exploration
                if random.random() < epsilon:
                    player = current_state.PlayerEntity.entity
                    goal = current_state.GoalLocation
                    dx = goal.x - player.x
                    dy = goal.y - player.y
                    
                    if random.random() < 0.8:  # 80% toward goal
                        if abs(dx) > abs(dy):
                            action = game_state.GameActions.Right if dx > 0 else game_state.GameActions.Left
                        else:
                            action = game_state.GameActions.Down if dy > 0 else game_state.GameActions.Up
                    else:
                        action = game_state.GameActions(random.randint(1, 4))
                else:
                    action = self.GetAction(current_state)

                # Get old distance
                player = current_state.PlayerEntity.entity
                goal = current_state.GoalLocation
                old_dist = math.sqrt(
                    (goal.x + goal.width/2 - player.x - player.width/2)**2 + 
                    (goal.y + goal.height/2 - player.y - player.height/2)**2
                )

                # Take action
                observation = state.Update(action)
                
                # Get new distance
                player = state.PlayerEntity.entity
                new_dist = math.sqrt(
                    (goal.x + goal.width/2 - player.x - player.width/2)**2 + 
                    (goal.y + goal.height/2 - player.y - player.height/2)**2
                )

                # Simple but effective rewards
                if observation.value == 1:  # Goal!
                    reward = 100.0
                    done = True
                    goals_reached += 1
                elif observation.value == -1:  # Crash
                    reward = -50.0
                    done = True
                    crashes += 1
                else:
                    # Strong reward for getting closer
                    reward = (old_dist - new_dist) * 10.0
                    if new_dist < 50:
                        reward += 10.0
                    reward -= 0.2  # Small time penalty
                
                episode_reward += reward
                self.remember(current_state, action.value, state, reward, done)
                
                if len(self.memory) >= self.batch_size:
                    self.replay()
                
                current_state = deepcopy(state)
            
            # Update target network
            if episode % 100 == 0 and episode > 0:
                self.target_model.load_state_dict(self.deep_q_learning_model.state_dict())
            
            if episode % 500 == 0:
                print(f"Episode {episode:4d}/{episodes} | Goals: {goals_reached:3d} | Crashes: {crashes:3d} | ε: {epsilon:.3f}")
        
        print(f"\n✅ Training complete! Goals: {goals_reached} | Crashes: {crashes}")
        print(f"Success rate: {(goals_reached/(goals_reached+crashes)*100):.1f}%\n")


### ------- You can make changes to this file from above this line --------------

    # This is a custom Evaluation function. You should not change this function
    # You can add other methods, or other functions to perform evaluation for
    # yourself. However, this evalution function will be used to evaluate your model
    def EvaluateModel(self):
        attacked = 0
        reached_goal = 0
        state = game_state.GameState()
        for _ in tqdm(range(100000)):
            action = self.GetAction(state)
            obs = state.Update(action)
            if(obs==game_state.GameObservation.Enemy_Attacked):
                attacked += 1
            elif(obs==game_state.GameObservation.Reached_Goal):
                reached_goal += 1
        return (attacked, reached_goal)