import mujoco
import mujoco.viewer
import numpy as np
from teleop import KeyboardTeleop

model = mujoco.MjModel.from_xml_path(r"skydio_x2\scene.xml")
data = mujoco.MjData(model)

teleop = KeyboardTeleop(num_motors=4)
viewer = mujoco.viewer.launch_passive(model,data)
def main():
    motor_ctrl = np.zeros(4)
    done = False
    while (not done):
        teleop.draw_ui()
        motor_ctrl, done = teleop.get_action()
        data.ctrl[:] += motor_ctrl
        data.ctrl = data.ctrl[:].clip(0,13)
        mujoco.mj_step(model,data)
        viewer.sync()

    teleop.close()

if __name__ == "__main__":
    main()

        