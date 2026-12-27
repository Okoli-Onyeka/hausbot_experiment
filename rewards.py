import numpy as np

def calculate_reward(
        target_velocity,
        velocity,
        slip,
        adhesion,
        max_adhesion,
        failed
):
    
    velocity_error = target_velocity - velocity

    tracking_reward = np.exp(
        -(velocity_error / 0.08) ** 2
    )

    slip_penalty = 0.2 * min(
        (slip / 0.15) ** 2, 10.0
    )

    adhesion_penalty = 0.08 * (adhesion / max_adhesion) ** 2

    failure_penalty = 10.0 if failed else 0.0

    return float(tracking_reward - slip_penalty - adhesion_penalty - failure_penalty)