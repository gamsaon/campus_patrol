"""Launch only the student's stack. AvSim controls the simulation lifecycle."""
import os
from pathlib import Path
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch.events import Shutdown
from launch.actions import EmitEvent


def start(context):
    root = Path(get_package_share_directory('campus_patrol'))
    binary = Path(get_package_prefix('campus_patrol'))/'lib/campus_patrol/patrol_voxel'
    args = [LaunchConfiguration(k).perform(context)
            for k in ('gui', 'browser', 'siren', 'photos', 'port', 'device')]
    return [ExecuteProcess(
        cmd=['/usr/bin/python3', '-B', '-u', str(root/'scripts/run.py'), str(binary), *args],
        additional_env={'PATROL_SHARE': str(root)}, output='screen',
        on_exit=[EmitEvent(event=Shutdown(reason='Patrol process finished'))])]


def generate_launch_description():
    graphical = bool(os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY'))
    flags = {'gui': 'true' if graphical else 'false', 'browser': 'true',
             'siren': 'true', 'photos': 'true'}
    return LaunchDescription([
        *(DeclareLaunchArgument(k, default_value=v, choices=['true', 'false']) for k, v in flags.items()),
        DeclareLaunchArgument('port', default_value='8770'),
        DeclareLaunchArgument('device', default_value='0', choices=['0', 'cpu']),
        OpaqueFunction(function=start)])
