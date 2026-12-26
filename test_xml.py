import mujoco
import mujoco.viewer
import time

from pathlib import Path

MODEL_PATH = (Path(__file__).parent / "models" / "crawler.xml")

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        mujoco.mj_step(model, data)

        # print("Position:", data.qpos[:3])
        # print("Velocity:", data.qvel[:3])

        viewer.sync()
        time.sleep(model.opt.timestep)