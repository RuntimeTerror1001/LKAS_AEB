#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from lkas_aeb_msgs.msg import Obstacle, ObstacleArray
from geometry_msgs.msg import PointStamped
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
from lkas_aeb_perception.detectors.obstacle_detector import ObstacleDetector

class RearPerceptionNode(Node):
    def __init__(self):
        super().__init__('rear_perception_node')

        # ========================
        # PARAMETERS
        # ========================
        model_path = self.declare_parameter('model_path', '').value

        # TF Buffer for Radar Transform
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ========================
        # DETECTORS
        # ======================== 
        self.camera_detector = ObstacleDetector(
            model_path=model_path,
            class_list=[2, 3, 5, 7],
            conf_thres=0.5,
            focal_length=400.0,
            roi_config=None
        )
        self.bridge = CvBridge()

        # ========================
        # ROS COMMUNICATION SETUP
        # ========================
        # Subscribers
        self.create_subscription(
            Image, '/carla/hero/rgb_rear/image', self.camera_cb, 10
        )

        self.create_subscription(
            PointCloud2, '/carla/hero/radar_rear', self.radar_cb, 10
        )

        # Publishers
        self.pub_cam = self.create_publisher(
            ObstacleArray, '/perception/rear/camera_obstacles', 10)

        self.pub_radar = self.create_publisher(
            PointCloud2, '/perception/rear/radar', 10)
        
        self.get_logger().info("Rear Perception Node Initialized")

    def camera_cb(self, msg):
        """
        Process Rear Camera: YOLO Detecction -> ObstacleArray
        """
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            _, detected_obs = self.camera_detector.detect(cv_img, msg.header.stamp)

            obs_array = ObstacleArray()
            obs_array.header = msg.header
            obs_array.header.frame_id = "hero"

            for det in detected_obs:
                # Transform visual detection to base_link (hero) coords
                # Cam: Looking Back (Yaw = 180)
                # det.poisition.x is +ve distance from cam
                # In 'hero' frame, rear is -ve x
                det.position.x = -abs(det.position.x)
                det.position.y = -det.position.y # Cam Right is Vehicle Left
                obs_array.obstacles.append(det)

            self.pub_cam.publish(obs_array)
        
        except Exception as e:
            self.get_logger().error(f"Camera Error: {str(e)}")

    def radar_cb(self, msg):
        """
        Process Rear Radar: 
        1. Read Points (x,y,z,Velocity)
        2. Transform Position to 'hero' frame
        3. Republish as PointCloud2
        """
        try:   
            # 1. Get Transform (Radar -> Hero)
            try:
                trans = self.tf_buffer.lookup_transform(
                    'hero',
                    msg.header.frame_id,
                    rclpy.time.Time()
                )
            except Exception as e:
                # TF might not be ready immediately
                return
            
            # 2. Read Points (using sensor_msgs_py)
            # Extract the custom 'Velocity' field
            points = point_cloud2.read_points(
                msg, field_names=['x', 'y', 'z', 'Velocity'],
                skip_nans=True
            )

            transformed_points = []

            for p in points:
                r_x, r_y, r_z, r_vel = p

                # 3. Transform Point Geoetry
                p_stamped = PointStamped()
                p_stamped.point.x = float(r_x)
                p_stamped.point.y = float(r_y)
                p_stamped.point.z = float(r_z)

                # Apply TF
                p_trans = do_transform_point(p_stamped, trans)

                # 4. Store transformed point + ori. velocity
                transformed_points.append([
                    p_trans.point.x,
                    p_trans.point.y,
                    p_trans.point.z,
                    float(r_vel)
                ])

                # 5. Create new PC2
                if not transformed_points:
                    return
                
                header = msg.header
                header.frame_id = "hero"

                fields = [
                    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                    PointField(name='Velocity', offset=12, datatype=PointField.FLOAT32, count=1),
                ]

                pc2_msg = point_cloud2.create_cloud(header, fields, transformed_points)
                self.pub_radar.publish(pc2_msg)

        except Exception as e:
            self.get_logger().error(f"Radar Error: {str(e)}")

# ========================
# MAIN FUNCTION
# ========================

def main(args=None):
    """
    Main function to initialize and run the perception node.
    
    Args:
        args: Command line arguments (optional)
    """
    rclpy.init(args=args)
    node = RearPerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__=='__main__':
    main() 