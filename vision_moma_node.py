import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from std_msgs.msg import Header
import sensor_msgs_py.point_cloud2 as pc2

class VisionMobileManipulator(Node):
    def __init__(self):
        super().__init__('vision_mobile_manipulator')
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.pc_pub = self.create_publisher(PointCloud2, '/camera/depth/points', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/vision_markers', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.joint_names = [
            'joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6',
            'left_finger_joint', 'right_finger_joint'
        ]

        # Mission stages: (amr_x, amr_yaw, [j1..j6, lf, rf], holds_object, duration_s, label)
        self.stages = [
            (0.0, 0.0, [0.0, -0.3, 0.6, 0.0, 0.3, 0.0, 0.0, 0.0], False, 2.5, "STAGE 1: AMR Navigating to Pick Station"),
            (0.85, 0.0, [0.0, -0.2, 0.5, 0.0, 0.4, 0.0, 0.0, 0.0], False, 2.5, "STAGE 2: 3D RGB-D PointCloud Scanning Target"),
            (0.85, 0.0, [0.0, 0.62, 0.68, 0.0, 0.25, 0.0, 0.0, 0.0], False, 2.5, "STAGE 3: 6-DOF Arm Reaching Detected (X,Y,Z)"),
            (0.85, 0.0, [0.0, 0.62, 0.68, 0.0, 0.25, 0.0, 0.018, 0.018], True, 1.5, "STAGE 4: Precision Gripper Grasp Locked"),
            (0.85, 0.0, [0.0, -0.2, 0.5, 0.0, 0.4, 0.0, 0.018, 0.018], True, 2.0, "STAGE 5: Lifting Payload Clear of Table"),
            (0.85, 1.57, [0.0, -0.2, 0.5, 0.0, 0.4, 0.0, 0.018, 0.018], True, 2.5, "STAGE 6: AMR Rotating to Drop Station"),
            (0.85, 1.57, [0.0, 0.62, 0.68, 0.0, 0.25, 0.0, 0.018, 0.018], True, 2.0, "STAGE 7: Descending to Place Target"),
            (0.85, 1.57, [0.0, 0.62, 0.68, 0.0, 0.25, 0.0, 0.0, 0.0], False, 1.5, "STAGE 8: Released & Returning Home"),
            (0.0, 0.0, [0.0, -0.3, 0.6, 0.0, 0.3, 0.0, 0.0, 0.0], False, 2.5, "STAGE 9: Cycle Complete - Ready")
        ]

        self.stage_idx = 0
        self.t_in_stage = 0.0
        self.dt = 0.05  # 20 Hz
        self.prev_amr_x = 0.0
        self.prev_amr_yaw = 0.0
        self.prev_joints = [0.0, -0.3, 0.6, 0.0, 0.3, 0.0, 0.0, 0.0]
        self.object_placed = False

        self.timer = self.create_timer(self.dt, self.update_loop)
        self.get_logger().info("3D Vision Mobile Manipulator Node Started!")

    def cosine_interp(self, a, b, alpha):
        s = 0.5 * (1.0 - math.cos(math.pi * alpha))
        return a + s * (b - a)

    def publish_pointcloud(self, now, obj_world_x, obj_world_y, obj_world_z):
        # Generate synthetic 3D RGB-D point cloud of Pick Table + Target Object in odom frame
        pts = []
        # Table surface points (x: 1.35..1.75, y: -0.35..0.35, z: 0.32)
        xs = np.linspace(1.35, 1.75, 22)
        ys = np.linspace(-0.35, 0.35, 22)
        for x in xs:
            for y in ys:
                rgb = (120 << 16) | (130 << 8) | 145
                pts.append([float(x), float(y), 0.32, float(rgb)])

        # Target Workpiece 3D Cluster (bright orange/red cluster)
        oxs = np.linspace(obj_world_x - 0.04, obj_world_x + 0.04, 8)
        oys = np.linspace(obj_world_y - 0.04, obj_world_y + 0.04, 8)
        ozs = np.linspace(obj_world_z - 0.03, obj_world_z + 0.03, 6)
        for x in oxs:
            for y in oys:
                for z in ozs:
                    rgb = (255 << 16) | (70 << 8) | 20
                    pts.append([float(x), float(y), float(z), float(rgb)])

        header = Header(stamp=now, frame_id='odom')
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        cloud = pc2.create_cloud(header, fields, pts)
        self.pc_pub.publish(cloud)

    def publish_markers(self, now, obj_x, obj_y, obj_z, stage_text):
        ma = MarkerArray()

        # 1. Pick Table
        t1 = Marker()
        t1.header.frame_id = 'odom'
        t1.header.stamp = now
        t1.ns = 'workcell'
        t1.id = 1
        t1.type = Marker.CUBE
        t1.action = Marker.ADD
        t1.pose.position.x = 1.55
        t1.pose.position.y = 0.0
        t1.pose.position.z = 0.16
        t1.scale.x, t1.scale.y, t1.scale.z = 0.42, 0.72, 0.32
        t1.color.r, t1.color.g, t1.color.b, t1.color.a = 0.35, 0.38, 0.42, 0.85
        ma.markers.append(t1)

        # 2. Place Table (at 90 deg rotation)
        t2 = Marker()
        t2.header.frame_id = 'odom'
        t2.header.stamp = now
        t2.ns = 'workcell'
        t2.id = 2
        t2.type = Marker.CUBE
        t2.action = Marker.ADD
        t2.pose.position.x = 0.85
        t2.pose.position.y = 0.70
        t2.pose.position.z = 0.16
        t2.scale.x, t2.scale.y, t2.scale.z = 0.72, 0.42, 0.32
        t2.color.r, t2.color.g, t2.color.b, t2.color.a = 0.25, 0.45, 0.35, 0.85
        ma.markers.append(t2)

        # 3. Target Workpiece Cube
        obj = Marker()
        obj.header.frame_id = 'odom'
        obj.header.stamp = now
        obj.ns = 'workcell'
        obj.id = 3
        obj.type = Marker.CUBE
        obj.action = Marker.ADD
        obj.pose.position.x = obj_x
        obj.pose.position.y = obj_y
        obj.pose.position.z = obj_z
        obj.scale.x, obj.scale.y, obj.scale.z = 0.07, 0.07, 0.07
        obj.color.r, obj.color.g, obj.color.b, obj.color.a = 1.0, 0.25, 0.05, 1.0
        ma.markers.append(obj)

        # 4. 3D Vision Detection Bounding Box (Green Wireframe)
        bbox = Marker()
        bbox.header.frame_id = 'odom'
        bbox.header.stamp = now
        bbox.ns = 'vision_det'
        bbox.id = 4
        bbox.type = Marker.CUBE
        bbox.action = Marker.ADD
        bbox.pose.position.x = obj_x
        bbox.pose.position.y = obj_y
        bbox.pose.position.z = obj_z
        bbox.scale.x, bbox.scale.y, bbox.scale.z = 0.11, 0.11, 0.11
        bbox.color.r, bbox.color.g, bbox.color.b, bbox.color.a = 0.0, 1.0, 0.2, 0.35
        ma.markers.append(bbox)

        # 5. Live 3D HUD Telemetry Text
        txt = Marker()
        txt.header.frame_id = 'odom'
        txt.header.stamp = now
        txt.ns = 'hud'
        txt.id = 5
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.pose.position.x = 0.85
        txt.pose.position.y = 0.0
        txt.pose.position.z = 1.15
        txt.scale.z = 0.07
        txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 1.0, 1.0, 1.0
        txt.text = f"{stage_text}\n3D Target Pose: X={obj_x:.2f}m, Y={obj_y:.2f}m, Z={obj_z:.2f}m"
        ma.markers.append(txt)

        self.marker_pub.publish(ma)

    def update_loop(self):
        now = self.get_clock().now().to_msg()
        target_x, target_yaw, target_joints, holds_obj, dur, label = self.stages[self.stage_idx]

        alpha = min(1.0, self.t_in_stage / dur)
        cur_x = self.cosine_interp(self.prev_amr_x, target_x, alpha)
        cur_yaw = self.cosine_interp(self.prev_amr_yaw, target_yaw, alpha)
        cur_joints = [self.cosine_interp(self.prev_joints[i], target_joints[i], alpha) for i in range(8)]

        # Broadcast odom -> base_footprint TF
        tf_msg = TransformStamped()
        tf_msg.header.stamp = now
        tf_msg.header.frame_id = 'odom'
        tf_msg.child_frame_id = 'base_footprint'
        tf_msg.transform.translation.x = cur_x
        tf_msg.transform.translation.y = 0.0
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.z = math.sin(cur_yaw / 2.0)
        tf_msg.transform.rotation.w = math.cos(cur_yaw / 2.0)
        self.tf_broadcaster.sendTransform(tf_msg)

        # Publish JointStates
        js = JointState()
        js.header.stamp = now
        js.name = self.joint_names
        js.position = cur_joints
        self.joint_pub.publish(js)

        # Compute Object Position (Pick table, Carried by Gripper, or Placed on Drop Table)
        if holds_obj:
            reach = 0.56 if cur_joints[1] > 0.3 else 0.42
            height = 0.36 if cur_joints[1] > 0.3 else 0.62
            obj_x = cur_x + reach * math.cos(cur_yaw)
            obj_y = reach * math.sin(cur_yaw)
            obj_z = height
        elif self.stage_idx >= 7:
            obj_x, obj_y, obj_z = 0.85, 0.56, 0.36
        else:
            obj_x, obj_y, obj_z = 1.42, 0.0, 0.36

        self.publish_pointcloud(now, obj_x, obj_y, obj_z)
        self.publish_markers(now, obj_x, obj_y, obj_z, label)

        self.t_in_stage += self.dt
        if self.t_in_stage >= dur:
            self.prev_amr_x = target_x
            self.prev_amr_yaw = target_yaw
            self.prev_joints = list(target_joints)
            self.t_in_stage = 0.0
            self.stage_idx = (self.stage_idx + 1) % len(self.stages)
            self.get_logger().info(self.stages[self.stage_idx][5])

def main():
    rclpy.init()
    node = VisionMobileManipulator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
