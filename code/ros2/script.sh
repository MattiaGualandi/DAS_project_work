. /opt/ros/humble/setup.bash
cd task2_ws
colcon build --symlink-install --packages-select task2
. install/setup.bash
ros2 launch task2 param_launch.py mode:=agents
python3 plot_graphs.py
ros2 launch task2 param_launch.py mode:=visualizer
cd ..

