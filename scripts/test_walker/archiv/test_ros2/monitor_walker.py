import sys
import os

# --- PRECYZYJNY FIX ŚCIEŻEK ---
# Pobieramy ścieżkę do Twojego venv
venv_path = os.environ.get('VIRTUAL_ENV')
if venv_path:
    # Ścieżka do wewnętrznego ROS-a w Isaac Sim 4.x
    isaac_ros_path = os.path.join(venv_path, "lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/rclpy")
    if isaac_ros_path not in sys.path:
        sys.path.append(isaac_ros_path)

# Usuwamy tylko toksyczne ścieżki systemowe 3.10, zostawiając resztę nienaruszoną
sys.path = [p for p in sys.path if 'python3.10' not in p]

# Teraz importy powinny przejść gładko
import rclpy
from rclpy.node import Node
from mc_state_msgs.msg import RobotState

class MonitorNode(Node):
    def __init__(self):
        super().__init__('walker_monitor')
        self.sub = self.create_subscription(RobotState, '/walker/state', self.callback, 10)
        print("\n[OK] Połączono z Isaac Sim. Nasłuchiwanie /walker/state...")

    def callback(self, msg):
        print("\n" + "="*40)
        print(f" STAN ROBOTA - LICZBA STAWÓW: {len(msg.joint_states.name)}")
        # Wypiszmy pierwsze 5 stawów dla testu
        for i in range(min(5, len(msg.joint_states.name))):
            name = msg.joint_states.name[i]
            pos = msg.joint_states.position[i]
            print(f" [{i}] {name:25} | Poz: {pos:8.4f} rad")

def main():
    try:
        rclpy.init()
        node = MonitorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nZatrzymywanie monitora...")
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
