from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
from training_env import TrainingCrawlerEnv



RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)


#learning normal climbing
env = TrainingCrawlerEnv(randomize=False)

check_env(env)
env = Monitor(env)
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    n_epochs=5,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.001,
    policy_kwargs=dict(
        net_arch=dict(
            pi=[64, 64],
            vf=[64, 64]
        ),
        log_std_init=-1.5
    ),
    tensorboard_log=str(RESULTS / "logs"),
    verbose=1,
    device="cpu",
    seed=42
    )


#initialise the policy

initial_speed = 2.8
initial_adhesion = 170.0

config = env.unwrapped.config

inital_action = [2*initial_speed/config.max_wheel_speed-1, 2*initial_adhesion/config.max_adhesion-1]

with torch.no_grad():
    model.policy.action_net.bias.copy_(
        torch.tensor(inital_action)
    )

model.learn(total_timesteps=20_000)
model.save(RESULTS / "nominal_policy")


#learn disturbance adaptation

disturbed_env = Monitor( TrainingCrawlerEnv(randomize=True))
model.set_env(disturbed_env)
env.close()
model.learn(total_timesteps=80_000, reset_num_timesteps=False)
model.save(RESULTS / "disturbance_policy")

disturbed_env.close()