from dataclasses import dataclass

@dataclass
class Disturbance:

    start: float
    end: float

    friction: float | None = None

    force_x: float = 0.0
    force_y: float = 0.0
    force_z: float = 0.0

    def is_active(self, time):

        return self.start <= time < self.end