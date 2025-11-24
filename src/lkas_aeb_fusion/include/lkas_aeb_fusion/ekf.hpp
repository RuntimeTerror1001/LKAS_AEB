#pragma once
#include <Eigen/Dense>
#include <iostream>
#include <cmath>
#include <algorithm>

class EKF {
    public:
        // State: [px, py, vx, vy]
        Eigen::Vector4d x_;
        Eigen::Matrix4d P_; // State Covariance
        Eigen::Matrix4d F_; // State Transition
        Eigen::Matrix4d Q_; // Process Noise Covariance

        long long last_timestamp_;

        EKF() {
            x_.setZero();
            P_.setZero();
            F_.setZero();
            Q_.setZero();
        }

        void init(const Eigen::Vector4d& x_in, long long timestamp){
            x_ = x_in;
            // Initial Cov Matrix - High for velocity, lower for position
            P_ << 1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1000, 0,
                  0, 0, 0, 1000;
            last_timestamp_ = timestamp;
        }

        // ========================
        // PREDICT
        // ========================
        void predict(double dt){
            // Update F Matrix (State Transition)
            // x' = x + vx * dt
            // y' = y + vy * dt
            F_(0,2) = dt;
            F_(1,3) = dt;
            
            // Process Noise Covariance Q (Discrete Constant Velocity Model)
            // Assume acceleration is noise source
            double noise_ax = 9.0; // Variance of acceleration x
            double noise_ay = 9.0; // Variance of acceleration y

            double dt_2 = dt * dt;
            double dt_3 = dt_2 * dt;
            double dt_4 = dt_3 * dt;

            Q_ << dt_4/4*noise_ax, 0, dt_3/2*noise_ax, 0,
                  0, dt_4/4*noise_ay, 0, dt_3/2*noise_ay,
                  dt_3/2*noise_ax, 0, dt_2*noise_ax, 0,
                  0, dt_3/2*noise_ay, 0, dt_2*noise_ay;
            
            // Predict State
            x_ = F_ * x_;
            // Predict Covariance
            P_ = F_ * P_ * F_.transpose() + Q_;
        }

        // ========================
        // CAMERA UPDATE (LINEAR KALMAN FILTER)
        // MEASUREMENT z : [px,py]
        // ========================
        double getCameraNIS(const Eigen::Vector2d& z, const Eigen::Matrix2d& R){
            // Measurement Matrix H
            Eigen::Matrix<double, 2, 4> H;
            H << 1, 0, 0, 0,
                 0, 1, 0, 0;
            
            Eigen::Vector2d y = z - H * x_; // Innovation
            Eigen::Matrix2d S = H * P_ * H.transpose() + R; // Innovation Covariance

            // Mahalanobis Distance = y^T * S^-1 * y
            return y.transpose() * S.inverse() * y;
        }

        void updateLinear(const Eigen::Vector2d& z, const Eigen::Matrix2d& R){
            Eigen::Matrix<double, 2, 4> H;
            H << 1, 0, 0, 0,
                 0, 1, 0, 0;

            Eigen::Vector2d y = z - H * x_;
            Eigen::Matrix2d S = H * P_ * H.transpose() + R;
            Eigen::Matrix<double, 4, 2> K = P_ * H.transpose() * S.inverse(); // Kalman Gain

            // Update State
            x_ = x_ + K * y;
            // Update Covariance
            P_ = (Eigen::Matrix4d::Identity() - K * H) * P_;
        }

        // ========================
        // RADAR UPDATE (EXTENDED KALMAN FILTER)
        // MEASUREMENT z : [rho, phi, rho_dot]
        // ========================
        double getRadarNIS(const Eigen::Vector3d& z, const Eigen::Matrix3d& R){
            // Calculate predicted measurement h(x)
            double px = x_(0);
            double py = x_(1);
            double vx = x_(2);
            double vy = x_(3);

            double rho = sqrt(px*px + py*py);
            double phi = atan2(py, px);
            // Avoid division by 0
            double rho_dot = (rho < 0.0001) ? 0 : (px*vx + py*vy) / rho;

            Eigen::Vector3d z_pred(rho, phi, rho_dot);
            Eigen::Vector3d y = z - z_pred;

            // Angle Normalization (-PI, PI)
            while (y(1) > M_PI) y(1) -= 2 * M_PI;
            while (y(1) < -M_PI) y(1) += 2 * M_PI;

            // Calulcate Jacobian Matrix Hj;
            Eigen::Matrix<double, 3, 4> Hj = calculateJacobian(x_);
            Eigen::Matrix3d S = Hj * P_ * Hj.transpose() + R;

            // Mahalanobis Distance
            return y.transpose() * S.inverse() * y;
        }

        void updateEKF(const Eigen::Vector3d& z, const Eigen::Matrix3d& R){
            double px = x_(0);
            double py = x_(1);
            double vx = x_(2);
            double vy = x_(3);

            double rho = sqrt(px*px + py*py);
            double phi = atan2(py, px);
            double rho_dot = (rho < 0.0001) ? 0 : (px*vx + py*vy) / rho;

            Eigen::Vector3d z_pred(rho, phi, rho_dot);
            Eigen::Vector3d y = z - z_pred;

            while (y(1) > M_PI) y(1) -= 2 * M_PI;
            while (y(1) < -M_PI) y(1) += 2 * M_PI;

            Eigen::Matrix<double, 3, 4> Hj = calculateJacobian(x_);
            Eigen::Matrix3d S = Hj * P_ * Hj.transpose() + R;
            Eigen::Matrix<double, 4, 3> K = P_ * Hj.transpose() * S.inverse();

            // Update State
            x_ = x_ + K * y;
            // Update Covariance
            P_ = (Eigen::Matrix4d::Identity() - K * Hj) * P_;
        }
    
    private:
        Eigen::Matrix<double, 3, 4> calculateJacobian(const Eigen::Vector4d& x_state){
            Eigen::Matrix<double, 3, 4> Hj;

            double px = x_state(0);
            double py = x_state(1);
            double vx = x_state(2);
            double vy = x_state(3);

            double c1 = px*px + py*py;
            double c2 = sqrt(c1);
            double c3 = (c1*c2);

            if (fabs(c1) < 0.0001){
                Hj.setZero();
                return Hj;
            }
            
            // Derivatives of polar coordinates w.r.t cartesian state [px, py, vx, vy]
            Hj << (px/c2), (py/c2), 0, 0,
                  -(py/c1), (px/c1), 0, 0,
                  py*(vx*py - vy*px)/c3, px*(px*vy - py*vx)/c3, px/c2, py/c2;
            
            return Hj;
        }
};