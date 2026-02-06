from setuptools import setup
import os
from glob import glob

package_name = 'multi_robot_controller_v2'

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
            'robot_interface_node = multi_robot_controller_v2.robot_interface_node:main',
            'system_coordinator_node = multi_robot_controller_v2.system_coordinator_node:main',
            'data_logger_node = multi_robot_controller_v2.data_logger_node:main',
            'acc_algorithm_node = multi_robot_controller_v2.acc_algorithm_node:main',
            'manual_control_node = multi_robot_controller_v2.manual_control_node:main',
            # Future algorithms can be added here:
            # 'pid_algorithm_node = multi_robot_controller_v2.pid_algorithm_node:main',
            'mpc_algorithm_node = multi_robot_controller_v2.mpc_algorithm_node:main',
            'residual_learning_node = multi_robot_controller_v2.residual_learning_node:main',
            'residual_learning_node_motor_cmd = multi_robot_controller_v2.residual_learning_node_motor_cmd:main',
            'newton_raphson_node = multi_robot_controller_v2.newton_raphson_node:main',
            'nn_learning_node = multi_robot_controller_v2.NN_Learning_Node:main',
            'pure_nn_learning_node = multi_robot_controller_v2.pure_nn_learning_node:main',
            'data_visualizer_node = multi_robot_controller_v2.data_visualizer_node:main',
        ],
    },
)
