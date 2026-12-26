import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


MODEL_PATH = (Path(__file__).parent / "models" / "crawler.xml")

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

body_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "crawler"
)

wheel_radius = 0.065
target_velocity = 0.15
adhesion_force = 150.0

wheel_speed = target_velocity / wheel_radius

mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:

    viewer.cam.lookat[:] = [0, 0, 1]
    viewer.cam.distance = 3
    viewer.cam.azimuth = 45
    viewer.cam.elevation = -10

    while viewer.is_running() and data.time < 20:

        start = time.perf_counter()

        # command all wheels
        data.ctrl[:] = wheel_speed

        #reset externally applied forces
        data.xfrc_applied[body_id] = 0

        # apply adhesion while close to wall
        distance_from_wall = data.xpos[body_id, 0]

        if distance_from_wall <= wheel_radius + 0.02:

            data.xfrc_applied[body_id, 0] = (-adhesion_force)

        mujoco.mj_step(model, data)

        viewer.sync()

        elapsed = time.perf_counter() - start

        time.sleep( 
            max(0, model.opt.timestep - elapsed)
        )