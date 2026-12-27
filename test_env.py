import time

import mujoco.viewer
import numpy as np

from environment import CrawlerEnv
from disturbances import Disturbance

from stable_baselines3 import PPO

model = PPO.load("results/disturbance_policy")


env = CrawlerEnv(
    disturbances=[ Disturbance(start=2.0, end=4.0, friction=0.35), Disturbance(start=5.0,end=6.0,force_z=-20.0)]
)

obs, info = env.reset()
wheel_speed = 0.15 / env.config.wheel_radius
adhesion = 150.0

action = np.array([

    2 * wheel_speed / env.config.max_wheel_speed - 1,

    2 * adhesion / env.config.max_adhesion - 1

], dtype=np.float32)


with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

    viewer.cam.lookat[:] = [0, 0, 1]
    viewer.cam.distance = 3
    viewer.cam.azimuth = 45
    viewer.cam.elevation = -10

    while viewer.is_running():

        start = time.perf_counter()

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        print(
            f"Time: {info['time']:.2f} | "
            f"Velocity: {info['velocity']:.3f} | "
            f"Slip: {info['slip']:.3f} | "
            f"Friction: {info['friction']:.2f} | "
            f"Reward: {reward:.3f}"
        )

        viewer.sync()

        if terminated or truncated:
            break

        elapsed = time.perf_counter() - start

        #sleep for leftover time
        time.sleep(max(0, env.dt - elapsed))

env.close()