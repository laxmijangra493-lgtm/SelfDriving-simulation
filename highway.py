import math
import os
import pygame
import torch
from car_env import HighwayCarEnv, ROAD_HALF_Y
from train import build_actor

WIDTH, HEIGHT = 1100, 620
SCALE = 45.0
ORIGIN_X, ORIGIN_Y = 140, HEIGHT // 2


def world_to_screen(x: float, y: float) -> tuple[int, int]:
    return int(ORIGIN_X + x * SCALE), int(ORIGIN_Y - y * SCALE)


def make_car_body_surface(length: int = 48, width: int = 24) -> pygame.Surface:
    surf = pygame.Surface((length, width), pygame.SRCALPHA)
    # Rear fixed tires
    pygame.draw.rect(surf, (18, 18, 22), (6, 0, 11, 4), border_radius=2)
    pygame.draw.rect(surf, (18, 18, 22), (6, width - 4, 11, 4), border_radius=2)
    # Chassis
    pygame.draw.rect(surf, (215, 52, 52), (2, 3, length - 4, width - 6), border_radius=7)
    pygame.draw.rect(surf, (238, 88, 88), (length - 16, 5, 11, width - 10), border_radius=4)
    pygame.draw.rect(surf, (30, 38, 52), (13, 5, 18, width - 10), border_radius=4)
    # Headlights
    pygame.draw.rect(surf, (255, 245, 165), (length - 4, 5, 3, 4))
    pygame.draw.rect(surf, (255, 245, 165), (length - 4, width - 9, 3, 4))
    return surf


def draw_car_with_wheels(screen: pygame.Surface, base_body: pygame.Surface, env: HighwayCarEnv, steer_cmd: float):
    cx, cy = world_to_screen(env.x, env.y)
    rotated_body = pygame.transform.rotate(base_body, -math.degrees(env.heading))
    screen.blit(rotated_body, rotated_body.get_rect(center=(cx, cy)).topleft)

    front_offset = 14.0 / SCALE
    half_track = 10.5 / SCALE
    wheel_angle = env.heading - steer_cmd * 0.45

    for side in (-1.0, 1.0):
        lx = front_offset * math.cos(env.heading) - (side * half_track) * math.sin(env.heading)
        ly = front_offset * math.sin(env.heading) + (side * half_track) * math.cos(env.heading)
        wx, wy = world_to_screen(env.x + lx, env.y + ly)

        wheel_surf = pygame.Surface((11, 4), pygame.SRCALPHA)
        pygame.draw.rect(wheel_surf, (15, 15, 18), (0, 0, 11, 4), border_radius=1)
        rot_wheel = pygame.transform.rotate(wheel_surf, -math.degrees(wheel_angle))
        screen.blit(rot_wheel, rot_wheel.get_rect(center=(wx, wy)).topleft)


def main():
    if not os.path.exists("car_actor.pt"):
        print("car_actor.pt not found. Run `python3 train.py` first.")
        return

    actor_mean = build_actor()
    actor_mean.load_state_dict(torch.load("car_actor.pt", map_location="cpu"))
    actor_mean.eval()

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("2D PPO Autonomous Highway Car")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 17)

    base_body = make_car_body_surface()
    if os.path.exists("car.png"):
        img = pygame.image.load("car.png").convert_alpha()
        base_body = pygame.transform.smoothscale(img, (48, 24))

    env = HighwayCarEnv(enforce_cruise=True)
    max_world_x = (WIDTH - ORIGIN_X - 60) / SCALE
    state = env.reset(random_start=False)
    env.spawn_target(max_world_x=max_world_x)
    state = env.get_state()

    reached_count = 0
    show_guides = True
    trail = []

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    state = env.reset(random_start=False)
                    env.spawn_target(max_world_x=max_world_x)
                    state = env.get_state()
                    trail.clear()
                elif event.key == pygame.K_g:
                    show_guides = not show_guides

        with torch.no_grad():
            action = actor_mean(state)
        steer_cmd = float(action[0].item())
        throttle_cmd = float(action[1].item())

        state, _, reached = env.step(steer_cmd, throttle_cmd)

        if env.x > max_world_x:
            env.x = 0.6
            trail.clear()
            env.spawn_target(max_world_x=max_world_x)
            state = env.get_state()

        if reached:
            reached_count += 1
            env.spawn_target(max_world_x=max_world_x)
            state = env.get_state()

        car_sx, car_sy = world_to_screen(env.x, env.y)
        trail.append((car_sx, car_sy))
        if len(trail) > 120:
            trail.pop(0)

        # Render highway
        screen.fill((36, 112, 60))
        road_top = ORIGIN_Y - int((ROAD_HALF_Y + 0.8) * SCALE)
        road_height = int((2.0 * ROAD_HALF_Y + 1.6) * SCALE)
        pygame.draw.rect(screen, (46, 50, 56), (0, road_top, WIDTH, road_height))

        pygame.draw.line(screen, (235, 235, 235), (0, road_top + 5), (WIDTH, road_top + 5), 4)
        pygame.draw.line(screen, (235, 235, 235), (0, road_top + road_height - 5), (WIDTH, road_top + road_height - 5), 4)

        for ly in (-2.3, 0.0, 2.3):
            _, lane_sy = world_to_screen(0.0, ly)
            for dash_x in range(0, WIDTH, 64):
                pygame.draw.line(screen, (235, 210, 85), (dash_x, lane_sy), (dash_x + 32, lane_sy), 2)

        if len(trail) > 1:
            pygame.draw.lines(screen, (95, 205, 255), False, trail, 2)

        tgt_sx, tgt_sy = world_to_screen(env.tx, env.ty)
        pygame.draw.circle(screen, (55, 225, 125), (tgt_sx, tgt_sy), 15, 3)
        pygame.draw.circle(screen, (55, 225, 125), (tgt_sx, tgt_sy), 5)

        if show_guides:
            pygame.draw.line(screen, (140, 240, 180), (car_sx, car_sy), (tgt_sx, tgt_sy), 1)
            nose_sx, nose_sy = world_to_screen(env.x + 1.4 * math.cos(env.heading), env.y + 1.4 * math.sin(env.heading))
            pygame.draw.line(screen, (255, 180, 60), (car_sx, car_sy), (nose_sx, nose_sy), 2)

        draw_car_with_wheels(screen, base_body, env, steer_cmd)

        dist = math.hypot(env.tx - env.x, env.ty - env.y)
        hud = (
            f"Speed: {env.speed:4.1f} m/s | Steer: {steer_cmd:+5.2f} | Throttle: {throttle_cmd:+5.2f} | "
            f"Dist: {dist:4.1f}m | Targets: {reached_count} | [G] Guides [R] Reset"
        )
        hud_surf = font.render(hud, True, (255, 255, 255))
        pygame.draw.rect(screen, (18, 22, 26), (12, 12, hud_surf.get_width() + 18, 30), border_radius=6)
        screen.blit(hud_surf, (21, 17))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()