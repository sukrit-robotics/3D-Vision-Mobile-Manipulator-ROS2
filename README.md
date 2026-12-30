

https://github.com/user-attachments/assets/4be2b1d1-884d-4a1e-94fe-b19790e07d27

# 3D Vision-Based Autonomous Mobile Manipulator (ROS 2 Jazzy)

An end-to-end **3D RGB-D Perception + Autonomous Mobile Robot (AMR) + 6-DOF Industrial Manipulator** simulation built natively on **ROS 2 Jazzy (Ubuntu 24.04)**.

## Key Features
- **Mobile Manipulator (MoMa) Architecture:** Differential-drive AMR chassis integrated with a 6-DOF articulated industrial arm and parallel-jaw gripper (`vision_moma.urdf`).
- **3D RGB-D PointCloud Perception:** Real-time `sensor_msgs/msg/PointCloud2` generation (`/camera/depth/points`) and 3D centroid object detection with live bounding-box visualization (`/vision_markers`).
- **Closed-Loop Pick-and-Place:** Cosine-interpolated 9-stage autonomous state machine executing navigation, 3D target localization, grasping, cross-station transport, and placement.

## Author
**Sukrit** | Robotics & Automation Engineering, Kurukshetra, India
