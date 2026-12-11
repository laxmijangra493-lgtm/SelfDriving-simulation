import math
import random
import torch

DT = 0.05
MAX_SPEED = 8.0
MIN_CRUISE_SPEED = 1.6
ACCEL_POWER = 6.0
TURN_RATE = 3.2
REACH_RADIUS = 0.9
ROAD_HALF_Y = 4.6


def wrap_angle(angle: float) -> float:
    """Keep angle within [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class HighwayCarEnv:
    def __init__(self, enforce_cruise: bool = False):
        self.enforce_cruise = enforce_cruise
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.speed = 2.0
        self.tx = 8.0
        self.ty = 0.0
        self.prev_dist = 8.0
        self.prev_steer = 0.0

    def reset(self, random_start: bool = True) -> torch.Tensor:
        if random_start:
            self.x = random.uniform(0.0, 6.0)
            self.y = random.uniform(-3.5, 3.5)
            self.heading = random.uniform(-math.pi / 2, math.pi / 2)
            self.speed = random.uniform(1.5, 5.5)
        else:
            self.x, self.y, self.heading, self.speed = 0.5, 0.0, 0.0, 2.5

        self.spawn_target()
        self.prev_dist = math.hypot(self.tx - self.x, self.ty - self.y)
        self.prev_steer = 0.0
        return self.get_state()

    def spawn_target(self, max_world_x: float = 20.0):
        """Spawn a reachable target on the highway ahead of the car."""
        if self.x > max_world_x - 3.5:
            self.tx = random.uniform(2.0, max(4.0, max_world_x - 2.5))
        else:
            low_x = max(1.5, self.x + 3.0)
            high_x = min(max_world_x - 1.2, self.x + 10.0)
            self.tx = random.uniform(low_x, max(low_x + 0.5, high_x))
        self.ty = random.uniform(-3.6, 3.6)
        self.prev_dist = math.hypot(self.tx - self.x, self.ty - self.y)

    def get_state(self) -> torch.Tensor:
        """Egocentric 4D state: [forward_err, lateral_err, angle_err, norm_speed]."""
        dx = self.tx - self.x
        dy = self.ty - self.y

        cos_h = math.cos(-self.heading)
        sin_h = math.sin(-self.heading)
        local_forward = (dx * cos_h - dy * sin_h) / 10.0
        local_lateral = (dx * sin_h + dy * cos_h) / 10.0

        target_angle = math.atan2(dy, dx)
        angle_err = wrap_angle(target_angle - self.heading) / math.pi
        norm_speed = self.speed / MAX_SPEED

        return torch.tensor(
            [local_forward, local_lateral, angle_err, norm_speed],
            dtype=torch.float32,
        )

    def step(self, steer_cmd: float, throttle_cmd: float):
        steer_cmd = max(-1.0, min(1.0, steer_cmd))
        throttle_cmd = max(-1.0, min(1.0, throttle_cmd))

        min_spd = MIN_CRUISE_SPEED if self.enforce_cruise else 0.0
        self.speed = max(min_spd, min(MAX_SPEED, self.speed + throttle_cmd * ACCEL_POWER * DT))
        self.heading = wrap_angle(self.heading + steer_cmd * TURN_RATE * DT)
        self.x += self.speed * math.cos(self.heading) * DT
        self.y = max(-ROAD_HALF_Y, min(ROAD_HALF_Y, self.y + self.speed * math.sin(self.heading) * DT))

        dist = math.hypot(self.tx - self.x, self.ty - self.y)
        progress = self.prev_dist - dist
        self.prev_dist = dist

        target_angle = math.atan2(self.ty - self.y, self.tx - self.x)
        alignment = math.cos(wrap_angle(target_angle - self.heading))

        steer_jerk = abs(steer_cmd - self.prev_steer)
        self.prev_steer = steer_cmd
        stall_pen = 0.25 if self.speed < 1.5 else 0.0
        effort_pen = 0.01 * (steer_cmd ** 2 + throttle_cmd ** 2) + 0.04 * steer_jerk

        reached = dist < REACH_RADIUS
        bonus = 10.0 if reached else 0.0
        reward = 5.5 * progress + 0.35 * alignment - stall_pen - effort_pen + bonus

        return self.get_state(), reward, reached