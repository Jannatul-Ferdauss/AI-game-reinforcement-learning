# AI Game with Reinforcement Learning

![game_image](game_screenshot.png)

## Game Description

This project is a simple 2D space game built using **Pygame**. The game runs on a rectangular screen where the player controls a **spaceship**, avoids moving **asteroids**, and tries to reach a **space station**.  

The spaceship can move in four directions, and the asteroids continuously move around the screen. If the player collides with an asteroid, it’s considered a failure. Reaching the space station means success. The game also includes visual elements like background images, sprite rotation, and a score display to make the gameplay more engaging.

## Agent

The AI agent takes control of the spaceship and learns how to navigate the environment on its own. Instead of following fixed rules, the agent learns from experience by interacting with the game. Over time, it improves its behavior by understanding which actions bring it closer to the goal and which ones lead to failure.

## Actions

At each step, the agent can choose one of the following actions:
- Move left  
- Move right  
- Move up  
- Move down  

Each action changes the position of the spaceship on the screen.

## Observations

The agent receives information about the current game state, which includes:
- The position and movement of the spaceship  
- The positions of all asteroids  
- The location of the space station  

These observations help the agent decide what action to take next.

## Reward Function

The reward system is designed to guide the agent toward better decisions:
- A large negative reward is given if the spaceship hits an asteroid  
- A large positive reward is given when the spaceship reaches the space station  
- A small penalty is applied when the agent does not make meaningful progress toward the goal  

This encourages the agent to reach the goal quickly while avoiding dangerous situations.

## Deep Q-Learning (DQL)

To train the agent, **Deep Q-Learning (DQL)** is used. This approach combines traditional Q-Learning with a neural network.  
The neural network estimates how good each possible action is in a given situation. By repeatedly playing the game and learning from rewards, the agent gradually improves its decision-making ability.

## QNetwork Class

The `QNetwork` class defines the neural network used by the agent. It takes the current game state as input and outputs a score (Q-value) for each possible action.  
The network is made up of several fully connected layers using ReLU activation functions, with the final layer producing the action values.

## Results

After training, the agent is able to reach the space station multiple times, although it still crashes into asteroids quite often. Its performance depends on factors such as the game layout, number of enemies, movement speed, and frame rate. Tweaking these values can improve or worsen the agent’s results.

## How to Run

1. Clone the repository  
2. Make sure Python and Pygame are installed  
3. Run the game using:
   ```bash
   python game.py
