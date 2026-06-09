import sys
import os
import time

# --- PRECYZYJNY FIX ŚCIEŻEK (Identyczny jak w monitorze) ---
venv_path = os.environ.get('VIRTUAL_ENV')
if venv_path:
    isaac_ros_path = os.path.join(venv_path, "lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/rclpy")
    if isaac_ros_path not in sys.path:
        sys.path.append(isaac_ros_path)

sys.path = [p for p in sys.path if 'python3.10' not in p]

# --- IMPORTY ---
import rclpy
from rclpy.node import Node
from mc_task_msgs.msg import JointCmd

def main():
    try:
        rclpy.init()
        node = rclpy.create_node('walker_action_sender')
        pub = node.create_publisher(JointCmd, '/walker/cmd/joint', 10)

        # Tworzymy komendę "pomachania"
        msg = JointCmd()
        # Wybierz staw ramienia z listy, którą widziałeś w monitorze
        msg.name = "L_shoulder_pitch_joint" 
        msg.control_mode = 2 # MODE_POSITION
        msg.position = -1.2  # Kąt w radianach (podniesienie ręki)
        msg.velocity = 0.5
        msg.effort = 20.0

        print(f"\n[AKCJA] Wysyłanie komendy do: {msg.name}")
        print(f"         Cel: {msg.position} rad | Tryb: POSITION")
        
        # Wysyłamy wiadomość
        pub.publish(msg)
        
        # ROS 2 potrzebuje chwili na rozgłoszenie wiadomości przed zamknięciem skryptu
        time.sleep(1.0)
        
        print("[OK] Komenda wysłana. Sprawdź okno Isaac Sim!")
        
    except Exception as e:
        print(f"[BŁĄD] Coś poszło nie tak: {e}")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
