import mujoco
import mujoco.viewer
# 1. Properly load and compile the XML model from its path

# path = f"""mujoco_menagerie/"""+""
model = mujoco.MjModel.from_xml_path(r"skydio_x2\scene.xml")
# 2. Initialize the simulation data state
data = mujoco.MjData(model)

# 3. Launch the blocking interactive viewer 
mujoco.viewer.launch(model, data)