from pathlib import Path

import gymnasium as gym
from gymnasium import spaces

import mujoco
import numpy as np

from config import Config
from rewards import calculate_reward


class CrawlerEnv(gym.Env):

    def __init__(self, config=None, disturbances=None):

        super().__init__()

        self.config = config or Config()
        self.disturbances = disturbances or []

        model_path = (Path(__file__).parent / "models" / "crawler.xml")

        self.model = mujoco.MjModel.from_xml_path(str(model_path))

        self.data = mujoco.MjData(self.model)

        self.body_id = self.model.body("crawler").id
        self.wall_id = self.model.geom("wall").id

        self.wheel_joint_ids = [self.model.joint(name).id for name in ["fl_joint", "fr_joint", "rl_joint", "rr_joint"]]

        self.wheel_vel_indices = (self.model.jnt_dofadr[self.wheel_joint_ids])

        self.dt = (self.model.opt.timestep * self.config.frame_skip)

        self.applied_adhesion = 0.0

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)

    
    def _get_obs(self):

        position = self.data.qpos[:3]
        velocity = self.data.qvel[:3]

        wheel_velocity = self.data.qvel[
            self.wheel_vel_indices
        ]

        wall_alignment = self.data.xmat[self.body_id, 0]

        observation = np.concatenate([
            [self.config.target_velocity],

            velocity,

            [position[0] - self.config.wheel_radius],

            [wall_alignment],

            wheel_velocity / self.config.max_wheel_speed,

            [
                self.applied_adhesion / self.config.max_adhesion
            ]
        ])

        return observation.astype(np.float32)
    
    def _apply_disturbances(self):

        friction = self.config.nominal_friction

        external_force = np.zeros(3)

        for disturbance in self.disturbances:

            if disturbance.is_active(self.data.time):

                if disturbance.friction is not None:

                    friction = disturbance.friction

                external_force += np.array([

                    disturbance.force_x,
                    disturbance.force_y,
                    disturbance.force_z

                ])

        self.model.geom_friction[self.wall_id, 0] = friction

        return external_force
    
    def _apply_action(self, action):

        action = np.clip(action, -1, 1)

        wheel_speed = ((action[0] + 1) / 2) * self.config.max_wheel_speed

        adhesion = ((action[1] + 1)/2) * self.config.max_adhesion

        self.data.ctrl[:] = wheel_speed

        external_force = self._apply_disturbances()

        self.applied_adhesion = 0.0

        distance = self.data.qpos[0]

        maximum_distance = (
            self.config.wheel_radius + self.config.adhesion_range
        )

        if distance <= maximum_distance:

            self.applied_adhesion = adhesion

        external_force[0] -= self.applied_adhesion

        self.data.xfrc_applied[self.body_id] = 0

        self.data.xfrc_applied[self.body_id, :3] = external_force

        return adhesion
    
    def _calculate_slip(self):

        wheel_angular_velocity = self.data.qvel[self.wheel_vel_indices]

        wheel_linear_velocity = (-self.config.wheel_radius * wheel_angular_velocity)

        actual_velocity = self.data.qvel[2]

        return float(np.mean(np.abs(wheel_linear_velocity - actual_velocity)))
    
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        self.model.geom_friction[self.wall_id, 0] = self.config.nominal_friction

        self.applied_adhesion = 0.0

        mujoco.mj_forward(self.model, self.data)

        return self._get_obs(), {}
    
    def step(self, action):

        #apply frameskip timeskip
        for _ in range(self.config.frame_skip):

            adhesion_command = self._apply_action(action)

            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

        x, y, z = self.data.qpos[:3]

        velocity = self.data.qvel[2]

        slip = self._calculate_slip()

        wall_alignment = self.data.xmat[self.body_id, 0]

        failed = bool(x > self.config.wheel_radius + 0.04 or z < 0.24 or abs(y) > 1.2 or wall_alignment < 0.7)

        reached_top = bool(z >= 2.65)

        reward = calculate_reward(
            target_velocity=self.config.target_velocity,
            velocity=velocity,
            slip=slip,
            adhesion=adhesion_command,
            max_adhesion=self.config.max_adhesion,
            failed=failed
        )

        terminated = failed or reached_top

        truncated = bool(self.data.time >= self.config.episode_duration)

        info = {"time": self.data.time,
                "height": float(z),
                "velocity": float(velocity),
                "velocity_error": float(self.config.target_velocity - velocity),
                "slip": slip,
                "adhesion": self.applied_adhesion,
                "friction": float(self.model.geom_friction[self.wall_id, 0]),
                "failed": failed
            }
        return (self._get_obs(), reward, terminated, truncated, info)