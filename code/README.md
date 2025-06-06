# Distributed Autonomous Systems Project 2024–25

## Overview

This repository contains the implementation of the course project for *Distributed Autonomous Systems 2024–25*, focused on distributed optimization techniques for cooperative multi-robot systems. The project is divided into two main tasks:

1. **Multi-Robot Target Localization** – implementing distributed consensus optimization to estimate the positions of unknown targets using noisy distance measurements.
2. **Aggregative Optimization for Multi-Robot Systems** – developing a distributed control algorithm to enable robots to move toward individual private targets while maintaining fleet cohesion.

The project includes both Python simulations and a ROS 2 implementation.

---

## Task Summary

### Task 1 – Multi-Robot Target Localization

- **Task 1.1** – Implement the **Gradient Tracking** algorithm for solving a consensus optimization problem over a network of agents using quadratic local cost functions. Simulate over various graph topologies (e.g., cycle, path, star) with weights computed via Metropolis-Hastings.
  
- **Task 1.2** – Extend the above implementation to the target localization problem using noisy measurements of robot-to-target distances. Each robot minimizes a local cost that depends on its relative distance to multiple targets.

### Task 2 – Aggregative Optimization

- **Task 2.1** – Implement a **Distributed Aggregative Tracking** algorithm to allow robots to:
  - Move toward private (fixed) targets.
  - Stay close to the team's barycenter for cohesion.
  
  Design cost functions accordingly and simulate the group behavior. Provide visualizations and cost/gradient evolution plots.

- **Task 2.2** – Implement the solution of Task 2.1 in **ROS 2**, using a distributed multi-node structure. Visualize robot behaviors using RViz and replicate simulation plots from the Python implementation.

---

## Python Implementations
Tasks 1.1, 1.2, and 2.1 are implemented in Python.

### Contents:
- `task_1.1.py/`
  - Implementation of Gradient Tracking for consensus optimization.
  - Simulations on different graph topologies.
  - Plots for cost and gradient evolution.

- `task_1.2.py/`
  - Target generation and noisy measurement model.
  - Gradient Tracking applied to multi-target localization.
  - Visualizations of target estimates and robot observations.

- `task_2.1.py/`
  - Cost design to attract robots to private targets while maintaining proximity.
  - Simulation loop and visualization of robot trajectories.
  - Animated output and convergence analysis.
 
- `utils.py/`
  - Contains utility functions for all other files.
---

### How to run it:
To run them you need to download the "python" folder located inside the "code" folder and open it in your editor.
From there, you can run all the python files.


## ROS 2 Implementation
Task 2.2 is implemented in ROS2.
This section includes the ROS 2 src folder to install the package "task2" and a script.sh file to automatically run the whole algorithm.

### Contents:
- `task2_ws/`
  - Contains all the required files to build the package
- `script.sh/`
  - Allow to run all the needed command consequently, it install ros2, then the package and setup, then run all the executable files; in particular it first run the agents and a reader that stores all the history for all the values, then a plot file is run to visualize cost and gradient behaviour and finally rviz2 visualization is run.
### How to run it:
Ensure to have a working docker_ws as described from DAS lectures.
Then ensure you have rviz2 installed, otherwise install it with the following commands:
```bash
sudo apt update
sudo apt install ros-humble-rviz2
source /opt/ros/humble/setup.bash
```
Then allow the script.sh to be executed using dos2unix, to do so run the following command:
```bash
sudo apt install dos2unix
dos2unix script.sh
./script.sh
```

