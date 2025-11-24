import cv2
import os 
import numpy as np
from ultralytics import YOLO
from geometry_msgs.msg import Point
from lkas_aeb_msgs.msg import Obstacle

class ObstacleDetector:
    """
        Real-time obstacle detection system using YOLOv8 with multi-object tracking.
        
        Features:
        - Object detection and classification
        - Distance estimation using object height
        - Velocity estimation with object tracking
        - Region of Interest (ROI) filtering for efficiency
        
        Input: Camera images from vehicle
        Output: Detected obstacles with position, distance, and velocity
    """

    def __init__(self, model_path, class_list, conf_thres, focal_length, roi_config=None):
        """
        Initialize obstacle detector with configuration parameters.

        Args:
            model_path (str): Path to YOLO weights (pt file)
            class_list (list): List of class IDs to detect
            conf_thres (float): Confidence threshold
            focal_length (float): Camera focal length for distance estimation
            roi_config (dict): ROI settings {'width_pct': 0.6, 'height_pct': 0.7}
        """
        
        # ========================
        # MODEL INITIALIZATION
        # ========================
        self.model = YOLO(os.path.expanduser(model_path))
        self.model.fuse()
        self.model.to('cuda') # Use GPU if available

        self.classes = class_list
        self.conf_thres = conf_thres
        self.focal_length = focal_length
        self.roi_config = roi_config if roi_config else {'width_pct': 1.0, 'y_start_pct': 0.0}

        # ========================
        # TRACKING VARIABLES
        # ========================
        self.active_tracks = {} # track_id: (bbox, velocity, last_frame, track_age)
        self.next_track_id = 0
        self.max_tracking_age = 30
        self.max_association_distance = 100
        self.frame_count = 0
        self.last_time = None
        self.frame_rate = 30.0

        # Class Heights (Meters)
        self.class_real_heights = {
            0: 1.7, # person
            1: 1.0, # bicycle
            2: 1.5, # car
            3: 1.3, # motorcycle
            5: 3.0, # bus
            7: 2.5  # truck
        }

    def create_roi_mask(self, image_shape):
        """
        Create Region of Interest mask to focus processing on road area.
        
        Args:
            image_shape (tuple): Image dimensions (height, width, channels)
            
        Returns:
            tuple: (mask, roi_bounds) where:
                - mask: Binary mask for ROI
                - roi_bounds: (xmin, ymin, xmax, ymax) coordinates
        """
        h, w = image_shape[:2]
        mask = np.zeros((h,w), dtype=np.uint8)

        width_pct =  self.roi_config.get('width_pct', 1.0)
        y_start = self.roi_config.get('y_start_pct', 0.0)

        roi_w = int(w*width_pct)
        x_center = w // 2
        x_min = x_center - (roi_w // 2)
        x_max = x_center + (roi_w // 2)
        y_min = int(h * y_start)

        mask[y_min:h, x_min:x_max] = 255
        return mask, (x_min, y_min, x_max, h)
    
    def estimate_distance(self, box, class_id):
        """
        Estimate distance to object using pinhole camera model.
        Formula: distance = (focal_length * real_height) / pixel_height
        
        Args:
            box (tuple): Bounding box coordinates (x1, y1, x2, y2)
            class_id (int): Object class identifier
            
        Returns:
            float: Estimated distance in meters (clipped to 1-200m range)
        """
        real_height = self.class_real_heights.get(class_id, 1.5)
        _, y1, _,y2 = box
        pixel_height = max(y2-y1, 1e-5)
        distance = (self.focal_length * real_height) / pixel_height

        return np.clip(distance, 1.0, 200.0)
    
    def cleanup_old_tracks(self):
        """
        Remove expired tracks to prevent memory leak.
        Tracks are expired if not updated for max_tracking_age frames.
        """
        expired_ids = [
            track_id for track_id, data in self.active_tracks.items()
            if self.frame_count - data['last_frame'] > self.max_tracking_age
        ]

        for track_id in expired_ids:
            del self.active_tracks[track_id]

    def associate_detections(self, curr_boxes):
        """
        Associate current detections with existing tracks using nearest neighbor matching.
        
        Args:
            curr_boxes (list): List of current detection bounding boxes
            
        Returns:
            dict: Mapping of detection_index to track_id
        """
        if not self.active_tracks:
            start_id = self.next_track_id
            matches = {i: start_id + i for i in range(len(curr_boxes))}
            self.next_track_id += len(curr_boxes)
            return matches

        matches = {}
        used_track_ids = set()

        for i, curr_box in enumerate(curr_boxes):
            curr_center = np.array([(curr_box[0] + curr_box[2]) / 2, (curr_box[1] + curr_box[3]) / 2])

            best_match = None
            min_distance = float('inf')

            for track_id, track_data in self.active_tracks.items():
                if track_id in used_track_ids:
                    continue

                # Skip very old tracks for association to prevent jumps
                if self.frame_count - track_data['last_frame'] > 5:
                    continue

                prev_box = track_data['bbox']
                velocity = track_data['velocity']

                prev_center = np.array([(prev_box[0] + prev_box[2]) / 2, (prev_box[1] + prev_box[3]) / 2])

                # Predict position based on previous velocity
                dt = max(1, self.frame_count - track_data['last_frame'])
                predicted_center = prev_center + velocity * dt

                # Calculate association cost
                distance = np.linalg.norm(curr_center - predicted_center)

                # Size similarity check
                curr_area = (curr_box[2] - curr_box[0]) * (curr_box[3] - curr_box[1])
                prev_area = (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1])
                size_ratio = min(curr_area, prev_area) / max(curr_area, prev_area)

                # Combined cost (lower == better)
                cost = distance * (2 - size_ratio) # Penalize size differences

                if cost < min_distance and distance < self.max_association_distance:
                    min_distance = cost
                    best_match = track_id

            if best_match is not None:
                matches[i] = best_match
                used_track_ids.add(best_match)
            else:
                # Create new track
                matches[i] = self.next_track_id
                self.next_track_id += 1
        
        return matches
    
    def calculate_velocity(self, curr_box, track_id, dt):
        """
        Calculate object velocity with exponential smoothing filter.
        
        Args:
            curr_box (tuple): Current bounding box coordinates
            track_id (int): Track identifier
            dt (float): Time delta in frames
            
        Returns:
            np.array: Smoothed velocity vector in pixels/frame
        """
        if track_id not in self.active_tracks:
            return np.array([0.0, 0.0])
        
        track_data = self.active_tracks[track_id]
        prev_box = track_data['bbox']
        prev_velocity = track_data['velocity']

        # Center displacement
        curr_center = np.array([(curr_box[0] + curr_box[2]) / 2, (curr_box[1] + curr_box[3]) / 2])
        prev_center = np.array([(prev_box[0] + prev_box[2]) / 2, (prev_box[1] + prev_box[3]) / 2])

        # Raw velocity (pixels / frame)
        raw_velocity = (curr_center - prev_center) / max(dt,1)

        # Apply exponential smoothing filter
        alpha = 0.3 # Smoothing factor (0 = no update, 1 = no smoothing)
        smoothed_velocity = alpha * raw_velocity + (1 - alpha) * prev_velocity

        # Limit maximum velocity (noise suppression)
        velocity_magnitude = np.linalg.norm(smoothed_velocity)
        if velocity_magnitude > 20:
            smoothed_velocity = smoothed_velocity * (20 / velocity_magnitude)

        return smoothed_velocity
    
    def calculate_speed_mps(self, velocity_pixels, box, class_id):
        """
        Convert pixel velocity to real-world speed in meters per second.
        
        Args:
            velocity_pixels (np.array): Velocity vector in pixels/frame
            box (tuple): Bounding box for scale estimation
            class_id (int): Object class for real-world size reference
            
        Returns:
            float: Speed in meters per second
        """
        # Estimate object height in pixels
        pixel_height = max(box[3] - box[1], 1e-5)

        # Use class-specific real height
        real_height = self.class_real_heights.get(class_id, 1.5)

        # Convert pixels to m/s
        meter_per_pixels = real_height / pixel_height
        velocity_magnitude = np.linalg.norm(velocity_pixels) * self.frame_rate

        return velocity_magnitude * meter_per_pixels
    
    def detect(self, image, stamp):
        """
        Main detection function that processes image and returns obstacles with tracking.
        
        Args:
            image (np.array): Input camera image (BGR format)
            stamp: ROS timestamp for timing calculations
            
        Returns:
            tuple: (visualization_image, obstacles_list) where:
                - visualization_image: Image with detection overlays
                - obstacles_list: List of tuples (x1, y1, x2, y2, distance, speed, class_id, track_id)
        """
        # ========================
        # TIMING AND FRAME UPDATE
        # ========================
        self.frame_count += 1
        curr_time = stamp.sec + stamp.nanosec / 1e9
        dt = 1.0

        if self.last_time is not None:
            frame_dt = (curr_time - self.last_time) * self.frame_rate
            # Clamp dt to avoid massive jumps if system lags
            dt = max(1, int(frame_dt))
        
        self.last_time = curr_time

        self.cleanup_old_tracks()

        # ========================
        # ROI PROCESSING
        # ========================
        # Create ROI Mask
        roi_mask, roi_bounds = self.create_roi_mask(image.shape)

        # ========================
        # YOLO INFERENCE
        # ========================
        # Run inference
        results = self.model(
            image, 
            classes=self.classes, 
            conf=self.conf_thres, 
            verbose=False
        )
        
        res = results[0]

        viz = image.copy()
        obstacles = []

        if len(res.boxes) == 0:
            return viz, obstacles 
        
        # ========================
        # DETECTION PROCESSING
        # ========================
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)

        # ROI Filtering
        nms_boxes = []
        nms_confs = []
        nms_classes = []

        xmin, ymin, xmax, ymax = roi_bounds

        for i, box in enumerate(boxes):
            cx = (box[0] + box[2]) // 2
            cy = (box[1] + box[3]) // 2

            # Check if detection center is w/i ROI
            if xmin <= cx <= xmax and ymin<= cy <= ymax:
                nms_boxes.append(box.tolist())
                nms_confs.append(float(confs[i]))
                nms_classes.append(int(cls_ids[i]))

        if not nms_boxes:
            return viz, []
        
        # ========================
        # NON-MAXIMUM SUPPRESSION
        # ========================
        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_confs, self.conf_thres, 0.4)

        # ========================
        # FINAL DETECTION PROCESSING
        # ========================
        if len(indices) > 0:
            indices = indices.flatten() if isinstance(indices, (list, np.ndarray)) else [indices]

            # Prepare valid boxes foor association
            valid_boxes = [nms_boxes[i] for i in indices]

            # MATCHING STEP
            matches = self.associate_detections(valid_boxes)

            for i, idx in enumerate(indices):
                box = nms_boxes[idx]
                cls_id = nms_classes[idx]
                track_id = matches[i]

                # 1. Distance Estimation
                dist = self.estimate_distance(box, cls_id)

                # 2. Lateral Offset Calculation
                img_cx = image.shape[1] / 2.0
                obj_cx = (box[0] + box[2]) / 2.0
                pixel_offset = obj_cx - img_cx
                # Simple projection: lateral_m = (pixel_offset * dist_m) / focal_length
                lateral = (pixel_offset * dist) / self.focal_length

                # 3. Velocity Calculation
                vel_px = self.calculate_velocity(box, track_id, dt)
                speed_mps = self.calculate_speed_mps(vel_px, box, cls_id)

                # 4. Update Tracks
                track_age = self.active_tracks.get(track_id, {}).get('track_age', 0) + 1
                self.active_tracks[track_id] = {
                    'bbox': box,
                    'velocity': vel_px,
                    'last_frame': self.frame_count,
                    'track_age': track_age
                }

                # 5. Create output message
                obs_msg = Obstacle()
                obs_msg.class_id = cls_id
                obs_msg.speed = float(speed_mps)
                obs_msg.relative_speed = 0.0
                obs_msg.track_id = int(track_id)
                obs_msg.bbox = [int(b) for b in box]
                # ROS Coordinate System : X forward, Y left, Z up
                # Our lateral is positive right (from image: Y right), so invert Y
                obs_msg.position = Point(x=float(dist), y=float(-lateral), z=0.0)
                obstacles.append(obs_msg)

                # 6. Visualization
                cv2.rectangle(viz, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
                label = f"ID{track_id} {dist:.1f}m"
                if speed_mps > 0.5:
                    label += f" {speed_mps:.1f}m/s"
                cv2.putText(viz, label, (box[0], box[1] - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2
                            )

            return viz, obstacles