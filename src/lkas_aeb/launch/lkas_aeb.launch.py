import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch_ros.actions import Node, ComposableNodeContainer, SetParameter
from launch_ros.descriptions import ComposableNode

def generate_launch_description():
    # Paths to package resources
    lkas_pkg = get_package_share_directory('lkas_aeb')
    
    carla_ros_bridge_path = get_package_share_directory('carla_ros_bridge')
    carla_spawn_objects_path = get_package_share_directory('carla_spawn_objects')
    waypoint_publisher_path = get_package_share_directory('carla_waypoint_publisher')
    
    # Config Paths
    lidar_params_path = os.path.join(lkas_pkg, 'config', 'params', 'lidar_front.yaml')
    lkas_params_path = os.path.join(lkas_pkg, 'config', 'params', 'lkas_params.yaml')
    aeb_params_path = os.path.join(lkas_pkg, 'config', 'params', 'aeb_params.yaml')
    rviz_config = os.path.join(lkas_pkg, 'config', 'rviz', 'lkas_aeb.rviz')

    # Model Path
    model_path = os.path.join(lkas_pkg, 'models', 'yolov8n.pt')

    # Launch CARLA ROS bridge
    carla_bridge = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(carla_ros_bridge_path
                         ,'carla_ros_bridge.launch.py')
        ),
        launch_arguments={
            'autopilot': 'False',
            'passive': 'False',
            'synchronous_mode': 'True',  
            'fixed_delta_seconds': '0.1',
        }.items()
    )

    ego_vehicle = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(carla_spawn_objects_path, 'carla_spawn_objects.launch.py')
        ),
        launch_arguments={
            'objects_definition_file':os.path.join(
                lkas_pkg, 'config', 'vehicle_setup.json'),
        }.items()
    )

    waypoint_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(waypoint_publisher_path, 'carla_waypoint_publisher.launch.py')
        )
    )

    # Launch ADAS nodes
    perception_node = Node(
        package = 'lkas_aeb_perception',
        executable = 'perception_node',
        name = 'perception_node',
        output = 'screen',
        parameters=[{
            'lkas_params_path': lkas_params_path,
            'model_path': model_path,
            'focal_length': 1100.0,
            'confidence_threshold': 0.5,
            'roi_width_pct': 0.8,
            'roi_y_start_pct': 0.3
        }] 
    )

    rear_perception_node = Node(
        package='lkas_aeb_perception',
        executable= 'rear_perception_node',
        name= 'rear_perception_node',
        output= 'screen',
        parameters=[{
            'model_path': model_path
        }]
    )

    vehicle_control_node = Node(
        package= 'lkas_aeb_control',
        executable= 'control_node',
        name= 'control_node',
        output= 'screen',
        parameters=[{
            'lkas_params_path': lkas_params_path,
            'aeb_params_path': aeb_params_path,
        }]
    )

    # Visualization Nodes
    map_publisher = Node(
        package= 'lkas_aeb',
        executable= 'map_publisher',
        name= 'map_publisher',
        output= 'screen'
    )

    vehicle_marker = Node(
        package= 'lkas_aeb',
        executable= 'carla_vehicle_marker',
        name= 'carla_vehicle_marker',
        output= 'screen'
    )

    viewer = Node(
        package= 'lkas_aeb',
        executable= 'viewer',
        name= 'viewer',
        output= 'screen'
    )

    # Spawn Traffic
    spawn_traffic = ExecuteProcess(
        cmd=['python3', os.path.join(lkas_pkg, 'scripts', 'spawn_traffic.py')],
        output='screen',
        name='spawn_traffic'
    )

    delayed_spawn_traffic = TimerAction(
        period = 20.0, 
        actions=[spawn_traffic]
    )

    # RViz visualization
    rviz_node = Node(
        package = 'rviz2',
        executable = 'rviz2',
        name = 'rviz2',
        arguments = ['-d', rviz_config] 
    )

    # Composable Node Container (Perception)
    perception_container = ComposableNodeContainer(
        name='perception_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        emulate_tty=True,
        arguments=['--ros_args', '--log-level', 'info', 'enable-intra-process-comms'],
        composable_node_descriptions=[
            ComposableNode(
                package='lkas_aeb_perception',
                plugin='lkas_aeb_perception::LidarPreprocNode',
                name='lidar_preproc',
                parameters=[lidar_params_path]
            ),
            ComposableNode(
                package='lkas_aeb_fusion',
                plugin='lkas_aeb_fusion::FrontFusionNode',
                name='front_fusion_node',
                parameters=[{
                    'iou_thresh': 0.3,
                    'base_link_frame': 'hero',
                    'camera_optical_frame': 'hero/rgb_front',
                    'max_lateral_offset': 3.6,
                }],
            ),
            ComposableNode(
                package='lkas_aeb_fusion',
                plugin='lkas_aeb_fusion::RearFusionNode',
                name='rear_fusion_node'
            ),
        ],
        output='screen'
    )

    return LaunchDescription([
        SetParameter(name='use_sim_time', value=True),
        carla_bridge,
        ego_vehicle,
        waypoint_launch,
        perception_node,
        rear_perception_node,
        vehicle_control_node,
        map_publisher,
        vehicle_marker, 
        delayed_spawn_traffic,
        viewer,
        rviz_node,
        perception_container,
    ])