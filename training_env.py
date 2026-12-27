from environment import CrawlerEnv
from disturbances import Disturbance


class TrainingCrawlerEnv(CrawlerEnv):

    def __init__(self, randomize=False):
        super().__init__()

        self.randomize = randomize

    def reset(self, seed=None, options=None):

        obs, info = super().reset(seed=seed, options=options)

        self.disturbances = []
        
        if self.randomize:
            rng = self.np_random
            friction_start = rng.uniform(1.5, 3.0)
            friction_duration = rng.uniform(0.8, 2.0)
            force_start = rng.uniform(5.0, 6.0)
            force_duration = rng.uniform(0.5, 1.5)

            self.disturbances = [
                Disturbance(start=friction_start, end = friction_start+friction_duration, friction = rng.uniform(0.35, 0.8)),
                Disturbance(start=force_start, end=force_start+force_duration, force_z=rng.uniform(-25.0, -5.0))
            ]

        return obs, info