#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "lkas_aeb_msgs/msg/obstacle_array.hpp"
#include "lkas_aeb_fusion/ekf.hpp"
#include <Eigen/Dense>
#include <map>

using std::placeholders::_1;

namespace lkas_aeb_fusion{
    class RearFusionNode : public rclcpp::Node {
        public:
            explicit RearFusionNode(const rclcpp::NodeOptions & options)
            : Node("rear_fusion_node", options) {
                // ========================
                // ROS COMMUNICATION SETUP
                // ========================
                // Subscribers

                // 1. Radar (Provides Distance + Velocity)
                sub_radar_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                    "/perception/rear/radar", 10, std::bind(&RearFusionNode::radar_cb, this, _1)
                );
                
                // 2. Camera (Provides Lateral Position + Classification)
                sub_camera_ = this->create_subscription<lkas_aeb_msgs::msg::ObstacleArray>(
                    "/perception/rear/camera_obstacles", 10, std::bind(&RearFusionNode::camera_cb, this, _1) 
                );

                // Publishers

                // 1. Data Publisher
                pub_fused_ = this->create_publisher<lkas_aeb_msgs::msg::ObstacleArray>(
                    "/perception/rear/fused_obstacles", 10);

                // 2. Viz Publisher
                pub_markers_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
                    "/perception/rear/markers", 10);

                // ========================
                // TUNING MATRICES (R)
                // ========================
                // Radar Measurement Noise [rho(m), phi(rad), rho_dot(m/s)]
                // Radar is very accurate in Range, noisy in Angle
                R_radar_ << 0.5, 0, 0,
                           0, 0.05, 0,
                           0, 0, 2.0;
                
                // Camera Measurement Noise [px(m), py(m)]
                // Camera is decent in Lateral (y), noisy in Depth (x)
                R_camera_ << 0.5, 0,
                            0, 0.5;

                RCLCPP_INFO(this->get_logger(), "Rear Fusion Node Initialized");
            }

        private:
            std::map<int, EKF> trackers_;
            int next_track_id_ = 0;
            const long long TRACK_TIMEOUT_SEC = 0.5;

            rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_radar_;
            rclcpp::Subscription<lkas_aeb_msgs::msg::ObstacleArray>::SharedPtr sub_camera_;
            rclcpp::Publisher<lkas_aeb_msgs::msg::ObstacleArray>::SharedPtr pub_fused_;
            rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_markers_;

            Eigen::Matrix3d R_radar_;
            Eigen::Matrix2d R_camera_;

            void radar_cb(const sensor_msgs::msg::PointCloud2::SharedPtr msg){
                long long curr_time = msg->header.stamp.sec * 1e6 + msg->header.stamp.nanosec / 1000;

                // Use iterators to read custom fields efficiently
                sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
                sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
                sensor_msgs::PointCloud2ConstIterator<float> iter_vel(*msg, "Velocity");

                for(; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_vel){
                    double x = *iter_x;
                    double y = *iter_y;
                    double rho_dot = *iter_vel;

                    // Convert to Polar for EKF Update
                    // NOTE: We calculate rho/phi from the vehicle center (hero)
                    // This would treat the transformed point as a measurement
                    // from a virtual radar at the vehicle center.
                    double rho = std::sqrt(x*x + y*y);
                    double phi = std::atan2(y, x);

                    Eigen::Vector3d z(rho, phi, rho_dot);

                    // 1. PREDICT & UPDATE
                    int best_id = -1;
                    double min_nis = 12.0; // Chi-Square Gate

                    for(auto& [id, ekf] : trackers_){
                        double dt = (curr_time - ekf.last_timestamp_) / 1e6;
                        if (dt > 0.001 && dt < 1.0) ekf.predict(dt);

                        double nis = ekf.getRadarNIS(z, R_radar_);
                        if (nis < min_nis){
                            min_nis = nis;
                            best_id = id;
                        }
                    }

                    // 2. RADAR UPDATE
                    if(best_id != -1){
                        trackers_[best_id].updateEKF(z,  R_radar_);
                        trackers_[best_id].last_timestamp_ = curr_time;
                    }
                    else{
                        // New Track
                        EKF new_ekf;
                        // Initialize velocity estimate from Doppler
                        // x < 0 (rear), if rho_det > 0 (approaching sensor)
                        // then object is moving in +x (towards 0)
                        double vx = rho_dot * std::cos(phi);
                        double vy = rho_dot * std::sin(phi);
                        
                        Eigen::Vector4d x_init(x, y, vx, vy);
                        new_ekf.init(x_init, curr_time);
                        trackers_[next_track_id_++] = new_ekf;
                    }
                }

                publish_tracks(msg->header);
            }

            void camera_cb(const lkas_aeb_msgs::msg::ObstacleArray::SharedPtr msg){
                long long curr_time = msg->header.stamp.sec * 1e6 + msg->header.stamp.nanosec / 1000;

                for(const auto& obs : msg->obstacles){
                    // Camera Measurement [px, py] in hero frame
                    Eigen::Vector2d z(obs.position.x, obs.position.y);

                    int best_id = -1;
                    double min_nis = 6.0;

                    for(auto& [id, ekf] : trackers_){
                        double dt = (curr_time - ekf.last_timestamp_) / 1e6;
                        if(dt > 0.001 && dt < 1.0) ekf.predict(dt);

                        double nis = ekf.getCameraNIS(z, R_camera_);
                        if (nis < min_nis){
                            min_nis = nis;
                            best_id = id;
                        }
                    }

                    // 3. Camera Update (Linear)
                    if(best_id != -1){
                        trackers_[best_id].updateLinear(z, R_camera_);
                        trackers_[best_id].last_timestamp_ = curr_time;
                    }
                }
            }

            void publish_tracks(const std_msgs::msg::Header& header){
                lkas_aeb_msgs::msg::ObstacleArray fused_msg;
                fused_msg.header = header;
                fused_msg.header.frame_id = "hero";

                visualization_msgs::msg::MarkerArray markers;

                long long now = this->get_clock()->now().nanoseconds() / 1000;

                for(auto it = trackers_.begin(); it != trackers_.end();){
                    EKF& ekf = it->second;

                    if((now - ekf.last_timestamp_) > 500000) { // 0.5s timeout
                        it = trackers_.erase(it);
                        continue;
                    }

                    // 1. Data Message
                    lkas_aeb_msgs::msg::Obstacle obs;
                    obs.track_id = it->first;
                    obs.position.x = ekf.x_(0);
                    obs.position.y = ekf.x_(1);

                    // Send raw X velocity (Maintain sign)
                    obs.relative_speed = ekf.x_(2);
                    obs.speed = std::sqrt(ekf.x_(2)*ekf.x_(2) + ekf.x_(3)*ekf.x_(3));

                    fused_msg.obstacles.push_back(obs);

                    // 2. Viz Message
                    visualization_msgs::msg::Marker box;
                    box.header = header;
                    box.header.frame_id = "hero";
                    box.ns = "rear_obstacles";
                    box.id = it->first;
                    box.type = visualization_msgs::msg::Marker::CUBE;
                    box.action = visualization_msgs::msg::Marker::ADD;
                    box.pose.position.x = ekf.x_(0);
                    box.pose.position.y = ekf.x_(1);
                    box.pose.position.z = 0.5;
                    box.scale.x = 2.0; // Length
                    box.scale.y = 1.8;
                    box.scale.z = 1.0;

                    if(obs.relative_speed > 5.0){
                        box.color.r = 1.0; box.color.g = 0.0; box.color.b = 0.0;
                    } else {
                        box.color.r = 0.0; box.color.g = 1.0; box.color.b = 0.0;
                    }
                    box.color.a = 0.5;
                    box.lifetime = rclcpp::Duration::from_seconds(0.1);
                    markers.markers.push_back(box);

                    // 3. Text Marker (ID + Velocity)
                    visualization_msgs::msg::Marker text;
                    text.header = header;
                    text.header.frame_id = "hero";
                    text.ns = "rear_info";
                    text.id = it->first + 1000;
                    text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
                    text.action = visualization_msgs::msg::Marker::ADD;
                    text.pose.position.x = ekf.x_(0);
                    text.pose.position.y = ekf.x_(1);
                    text.pose.position.z = 1.5;
                    text.scale.z = 0.5; // Text height
                    text.color.r = 1.0; text.color.g = 1.0; text.color.b = 1.0; text.color.a = 1.0;
                    
                    std::stringstream ss;
                    ss << "ID: " << it->first << "\nVx: " << std::fixed << std::setprecision(1) << obs.relative_speed;
                    text.text = ss.str();
                    text.lifetime = rclcpp::Duration::from_seconds(0.1);
                    markers.markers.push_back(text);

                    ++it;
                }
                pub_fused_->publish(fused_msg);
                pub_markers_->publish(markers);
            }
    };
} // namespace lkas_aeb_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(lkas_aeb_fusion::RearFusionNode)