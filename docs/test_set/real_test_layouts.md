# Real-arm test layouts (frozen)

Generated once from seed 7000 with `scripts/make_real_test_layouts.py`, before any training; regenerated 2026-10-19 with the v5 layout rules (desk, rest gripper, the real unjittered run2 view; draws with blocks outside left -2.5...26.0 cm or the bowl outside 2.4...21.6 cm skipped: 72; earlier sets kept as real_test_layouts_v1_pre_desk.* and real_test_layouts_v2_desk_v3rules.*). Never record these exact setups for training. Positions are cm from the centre of the follower's turning base to each object's centre: forward, and left (the robot's left; negative = its right). The JSON keeps the sim/base frame (forward there = shown + 3.9 cm). Yaw: the block's long side angle, 0 = pointing forward. Say the prompt exactly as written.

## 1. "load the green block into the bowl"  (bright daylight)

- bowl centre: 25.7 fwd, 10.6 left
- blue triangle: 12.7 fwd, 24.6 left, yaw 147°
- green cube: 8.7 fwd, 18.3 left, yaw 37°  ← target
- red triangle: 8.2 fwd, 10.4 left, yaw 133°

## 2. "pick up the object farthest from you and put it in the bowl"  (dim / evening daylight)

- bowl centre: 27.0 fwd, 8.0 left
- yellow triangle: 12.4 fwd, 24.9 left, yaw 101°  ← target
- red triangle: 10.4 fwd, 9.3 left, yaw 148°
- blue triangle: 11.4 fwd, 17.4 left, yaw 111°

## 3. "drop the blue thing in the bowl"  (lamp, blinds closed)

- bowl centre: 26.5 fwd, 9.9 left
- red brick: 8.5 fwd, 18.0 left, yaw 117°
- blue cube: 8.1 fwd, 10.1 left, yaw 72°  ← target
- yellow triangle: 7.4 fwd, 25.6 left, yaw 75°

## 4. "put the thing on your right in the bowl"  (bright daylight)

- bowl centre: 27.1 fwd, 7.6 left
- green brick: 9.2 fwd, 12.4 left, yaw 173°  ← target
- red cube: 7.4 fwd, 23.5 left, yaw 71°
- blue cube: 15.2 fwd, 23.0 left, yaw 121°

## 5. "stash the thing closest to you in the bowl"  (dim / evening daylight)

- bowl centre: 24.3 fwd, 14.5 left
- blue brick: 10.6 fwd, 25.7 left, yaw 73°
- yellow triangle: 26.7 fwd, -2.0 left, yaw 20°
- green cube: 8.3 fwd, 16.0 left, yaw 67°  ← target

## 6. "place the yellow rectangle in the bowl"  (lamp, blinds closed)

- bowl centre: 26.9 fwd, 8.3 left
- red brick: 9.3 fwd, 10.9 left, yaw 131°
- blue brick: 15.2 fwd, 23.8 left, yaw 106°
- yellow brick: 9.0 fwd, 19.2 left, yaw 88°  ← target

## 7. "put the green thing into the bowl"  (bright daylight)

- bowl centre: 26.7 fwd, 8.0 left
- red brick: 9.5 fwd, 15.2 left, yaw 28°
- blue triangle: 16.6 fwd, 21.6 left, yaw 135°
- green brick: 9.4 fwd, 25.1 left, yaw 38°  ← target

## 8. "drop the red square in the bowl"  (dim / evening daylight)

- bowl centre: 27.0 fwd, 7.8 left
- blue triangle: 10.9 fwd, 17.2 left, yaw 32°
- yellow brick: 13.2 fwd, 24.8 left, yaw 45°
- red cube: 10.1 fwd, 9.0 left, yaw 110°  ← target

## 9. "load the blue thing into the bowl"  (lamp, blinds closed)

- bowl centre: 25.9 fwd, 8.7 left
- green triangle: 7.4 fwd, 13.3 left, yaw 65°
- red triangle: 15.5 fwd, 22.9 left, yaw 92°
- blue cube: 7.4 fwd, 21.9 left, yaw 139°  ← target

## 10. "please put the yellow long block in the bowl"  (bright daylight)

- bowl centre: 25.7 fwd, 9.6 left
- yellow brick: 14.1 fwd, 25.1 left, yaw 168°  ← target
- green cube: 8.5 fwd, 10.0 left, yaw 6°
- blue triangle: 7.7 fwd, 18.9 left, yaw 173°

## 11. "can you put the green long block in the bowl"  (dim / evening daylight)

- bowl centre: 27.4 fwd, 6.6 left
- green brick: 12.8 fwd, 16.4 left, yaw 28°  ← target
- yellow triangle: 9.3 fwd, 9.4 left, yaw 164°
- blue cube: 7.9 fwd, 23.7 left, yaw 40°

## 12. "move the object closest to you into the bowl"  (lamp, blinds closed)

- bowl centre: 26.5 fwd, 8.8 left
- blue cube: 9.1 fwd, 12.0 left, yaw 178°  ← target
- yellow triangle: 16.9 fwd, 22.4 left, yaw 29°
- green cube: 8.8 fwd, 22.9 left, yaw 124°

## 13. "would you mind putting the red long block in the bowl"  (bright daylight)

- bowl centre: 24.0 fwd, 15.3 left
- blue cube: 26.7 fwd, -1.1 left, yaw 147°
- red brick: 9.8 fwd, 25.3 left, yaw 56°  ← target
- green cube: 8.8 fwd, 9.9 left, yaw 98°

## 14. "place the yellow long block into the bowl please"  (dim / evening daylight)

- bowl centre: 26.5 fwd, 8.0 left
- blue cube: 11.3 fwd, 16.9 left, yaw 172°
- yellow brick: 16.4 fwd, 22.5 left, yaw 162°  ← target
- red triangle: 9.5 fwd, 9.2 left, yaw 58°

## 15. "put the green roof in the bowl"  (lamp, blinds closed)

- bowl centre: 27.0 fwd, 8.1 left
- yellow triangle: 11.2 fwd, 13.3 left, yaw 35°
- blue triangle: 7.5 fwd, 25.2 left, yaw 85°
- green triangle: 17.1 fwd, 21.4 left, yaw 114°  ← target

## 16. "put the thing farthest from you into the bowl"  (bright daylight)

- bowl centre: 26.5 fwd, 9.6 left
- green brick: 11.2 fwd, 17.8 left, yaw 87°
- yellow cube: 8.8 fwd, 10.6 left, yaw 82°
- blue cube: 11.2 fwd, 25.7 left, yaw 140°  ← target

## 17. "stash the red cube in the bowl"  (dim / evening daylight)

- bowl centre: 25.6 fwd, 9.6 left
- green brick: 8.5 fwd, 14.8 left, yaw 153°
- red cube: 7.2 fwd, 24.7 left, yaw 85°  ← target
- yellow brick: 15.1 fwd, 23.4 left, yaw 3°

## 18. "place the red square into the bowl please"  (lamp, blinds closed)

- bowl centre: 26.4 fwd, 9.5 left
- blue cube: 11.6 fwd, 17.6 left, yaw 157°
- green brick: 12.5 fwd, 25.1 left, yaw 87°
- red cube: 10.3 fwd, 7.8 left, yaw 37°  ← target

## 19. "can you put the blue block in the bowl"  (bright daylight)

- bowl centre: 23.3 fwd, 16.4 left
- yellow triangle: 26.1 fwd, -0.7 left, yaw 8°
- green triangle: 8.3 fwd, 9.2 left, yaw 26°
- blue cube: 7.7 fwd, 23.4 left, yaw 161°  ← target

## 20. "drop the thing farthest from you in the bowl"  (dim / evening daylight)

- bowl centre: 23.7 fwd, 15.4 left
- blue triangle: 7.7 fwd, 20.2 left, yaw 124°
- red triangle: 27.0 fwd, -1.2 left, yaw 95°  ← target
- green cube: 7.3 fwd, 11.6 left, yaw 21°
