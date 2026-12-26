from dataclasses import dataclass

@dataclass
class Config:
    
    wheel_radius: float = 0.065

    target_velocity: float = 0.15

    max_wheel_speed: float = 8.0
    max_adhesion: float = 250.0

    nominal_friction: float = 0.9

    adhesion_range: float = 0.02

    episode_duration: float = 8.0
    frame_skip: int = 10