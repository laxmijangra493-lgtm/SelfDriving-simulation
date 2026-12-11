Our car runs in 2D highway and roads.
* **State** `s` (4 numbers): [dx, dy, angle_diff, speed] — distance to target along x and y, how far the car's nose is turned from the target, and current speed.

* **Actions** `a` (2 numbers in [-1, 1]): [steer, throttle] — steer turns the car's heading angle; throttle speeds up or slows down (speed stays >= 0 so it drives forward smoothly).

* **Reward** `r`: Rewards getting closer to (target_x, target_y), lightly penalizes heavy steering/throttle and big angle error, and gives a bonus when reaching the target.