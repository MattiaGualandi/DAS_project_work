from task2.utils_ros2 import generate_circle_points

N = 10
D = 2
MAX_ITER = 500
ALPHA = 0.05
GAMMA = 0.5
COMUNICATION_RATE = 1.0
TARGET_LOCATIONS = generate_circle_points(center=(0, 0), radius=50, n_points=N)