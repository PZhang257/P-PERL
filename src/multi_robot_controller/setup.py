from setuptools import setup
import os
from glob import glob

package_name = 'multi_robot_controller'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Include launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        # Include config files
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cats',
    maintainer_email='cats@rctb.com',
    description='Modular multi-robot control platform with plug-and-play algorithms',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'robot_interface_node = multi_robot_controller.robot_interface_node:main',
            'robot_interface_node_mpc_only = multi_robot_controller.robot_interface_node_mpc_only:main',
            'system_coordinator_node = multi_robot_controller.system_coordinator_node:main',
            'data_logger_node = multi_robot_controller.data_logger_node:main',
            'acc_algorithm_node = multi_robot_controller.acc_algorithm_node:main',
            'manual_control_node = multi_robot_controller.manual_control_node:main',
            # Future algorithms can be added here:
            # 'pid_algorithm_node = multi_robot_controller.pid_algorithm_node:main',
            'mpc_algorithm_node = multi_robot_controller.mpc_algorithm_node:main',
            'residual_learning_node = multi_robot_controller.residual_learning_node:main',
            'residual_learning_node_motor_cmd = multi_robot_controller.residual_learning_node_motor_cmd:main',
            'residual_learning_node_motor_cmd_perf = multi_robot_controller.residual_learning_node_motor_cmd_perf:main',
            'residual_learning_node_motor_cmd_two_head = multi_robot_controller.residual_learning_node_motor_cmd_two_head:main',
            'residual_learning_node_motor_cmd_three_head = multi_robot_controller.residual_learning_node_motor_cmd_three_head:main',
            'residual_learning_node_motor_cmd_e2e = multi_robot_controller.residual_learning_node_motor_cmd_e2e:main',
            'q_learning_residual_node = multi_robot_controller.q_learning_residual_node:main',
            'residual_learning_node_rl_ppo = multi_robot_controller.residual_learning_node_rl_ppo:main',
            'newton_raphson_node = multi_robot_controller.newton_raphson_node:main',
            'nn_learning_node = multi_robot_controller.NN_Learning_Node:main',
            'data_visualizer_node = multi_robot_controller.data_visualizer_node:main',
            # Tools
            'plot_e2e_debug = multi_robot_controller.plot_e2e_debug:main',
        ],
    },
)
