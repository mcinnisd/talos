# Real-arm test layouts (frozen)

Generated once from seed 7000 with `scripts/make_real_test_layouts.py`, before any training; regenerated 2026-10-13 to fit David's desk (draws with blocks outside left -2.5...26.0 cm or the bowl outside 2.4...21.6 cm skipped: 16; the pre-desk set is kept as real_test_layouts_v1_pre_desk.*). Never record these exact setups for training. Positions are cm from the centre of the follower's turning base to each object's centre: forward, and left (the robot's left; negative = its right). The JSON keeps the sim/base frame (forward there = shown + 3.9 cm). Yaw: the block's long side angle, 0 = pointing forward. Say the prompt exactly as written.

## 1. "stash the red object in the bowl"  (bright daylight)

- bowl centre: 21.7 fwd, 6.7 left
- green triangle: 10.5 fwd, 19.0 left, yaw 65°
- red cube: 5.8 fwd, 25.3 left, yaw 20°  ← target
- yellow triangle: 1.9 fwd, 14.9 left, yaw 25°

## 2. "put the blue roof in the bowl"  (dim / evening daylight)

- bowl centre: 21.0 fwd, 7.6 left
- yellow triangle: 1.9 fwd, 14.9 left, yaw 51°
- red triangle: 10.7 fwd, 25.0 left, yaw 135°
- blue triangle: 3.2 fwd, 22.3 left, yaw 126°  ← target

## 3. "place the yellow brick into the bowl please"  (lamp, blinds closed)

- bowl centre: 5.4 fwd, 19.1 left
- green brick: 16.0 fwd, 4.2 left, yaw 155°
- red cube: 23.9 fwd, 3.6 left, yaw 38°
- yellow brick: 22.5 fwd, 11.7 left, yaw 135°  ← target

## 4. "place the thing on your right into the bowl please"  (bright daylight)

- bowl centre: 21.5 fwd, 6.5 left
- blue brick: 4.8 fwd, 18.1 left, yaw 155°  ← target
- yellow cube: 13.4 fwd, 22.7 left, yaw 156°
- red triangle: 6.3 fwd, 25.9 left, yaw 63°

## 5. "stash the red triangle block in the bowl"  (dim / evening daylight)

- bowl centre: 21.8 fwd, 6.1 left
- yellow brick: 4.7 fwd, 21.8 left, yaw 105°
- blue triangle: 5.0 fwd, 12.3 left, yaw 34°
- red triangle: 14.1 fwd, 21.3 left, yaw 49°  ← target

## 6. "get the green brick into the bowl"  (lamp, blinds closed)

- bowl centre: 22.4 fwd, 5.9 left
- red triangle: 7.8 fwd, 24.8 left, yaw 50°
- blue cube: 9.3 fwd, 17.5 left, yaw 132°
- green brick: 1.6 fwd, 18.1 left, yaw 22°  ← target

## 7. "get the thing closest to you into the bowl"  (bright daylight)

- bowl centre: 21.8 fwd, 7.2 left
- blue brick: 4.7 fwd, 12.7 left, yaw 142°  ← target
- yellow cube: 5.2 fwd, 20.3 left, yaw 160°
- red brick: 11.6 fwd, 24.3 left, yaw 15°

## 8. "place the yellow triangle block into the bowl please"  (dim / evening daylight)

- bowl centre: 21.3 fwd, 7.5 left
- green triangle: 5.3 fwd, 25.8 left, yaw 120°
- yellow triangle: 1.1 fwd, 15.0 left, yaw 42°  ← target
- red cube: 12.4 fwd, 23.2 left, yaw 24°

## 9. "drop the object on your left into the dish"  (lamp, blinds closed)

- bowl centre: 21.7 fwd, 5.4 left
- blue cube: 8.7 fwd, 15.4 left, yaw 25°
- red cube: 0.6 fwd, 15.6 left, yaw 91°
- yellow brick: 9.2 fwd, 25.8 left, yaw 138°  ← target

## 10. "can you put the thing on your right in the bowl"  (bright daylight)

- bowl centre: 21.4 fwd, 8.5 left
- red triangle: 3.1 fwd, 24.3 left, yaw 47°
- blue triangle: 10.8 fwd, 22.2 left, yaw 74°
- green cube: 2.1 fwd, 14.3 left, yaw 9°  ← target

## 11. "please put the one on your right in the bowl"  (dim / evening daylight)

- bowl centre: 20.4 fwd, 9.0 left
- yellow brick: 2.9 fwd, 23.3 left, yaw 105°
- red triangle: 10.2 fwd, 25.0 left, yaw 158°
- blue brick: 2.8 fwd, 15.3 left, yaw 87°  ← target

## 12. "move the red triangle into the bowl"  (lamp, blinds closed)

- bowl centre: 21.7 fwd, 7.6 left
- yellow brick: 4.6 fwd, 24.5 left, yaw 20°
- red triangle: 12.1 fwd, 23.2 left, yaw 34°  ← target
- green triangle: 1.1 fwd, 14.3 left, yaw 44°

## 13. "drop the red object into the dish"  (bright daylight)

- bowl centre: 21.8 fwd, 7.3 left
- blue brick: 5.5 fwd, 14.5 left, yaw 173°
- yellow cube: 11.6 fwd, 24.2 left, yaw 39°
- red cube: 3.6 fwd, 23.1 left, yaw 166°  ← target

## 14. "drop the green rectangle in the bowl"  (dim / evening daylight)

- bowl centre: 22.2 fwd, 5.4 left
- red brick: 5.4 fwd, 12.9 left, yaw 110°
- yellow cube: 10.7 fwd, 22.8 left, yaw 158°
- green brick: 2.7 fwd, 21.7 left, yaw 171°  ← target

## 15. "put the one on your right into the bowl"  (lamp, blinds closed)

- bowl centre: 18.0 fwd, 15.8 left
- blue cube: 24.9 fwd, -2.0 left, yaw 100°  ← target
- green brick: 3.5 fwd, 25.7 left, yaw 53°
- red brick: 0.6 fwd, 14.6 left, yaw 74°

## 16. "pick up the yellow long block and put it in the bowl"  (bright daylight)

- bowl centre: 21.6 fwd, 5.9 left
- red cube: 1.4 fwd, 14.4 left, yaw 146°
- yellow brick: 3.7 fwd, 23.3 left, yaw 168°  ← target
- blue cube: 11.4 fwd, 21.6 left, yaw 103°

## 17. "would you mind putting the yellow brick in the bowl"  (dim / evening daylight)

- bowl centre: 5.5 fwd, 18.9 left
- green triangle: 23.7 fwd, 3.9 left, yaw 24°
- yellow brick: 15.4 fwd, 4.1 left, yaw 97°  ← target
- blue brick: 22.3 fwd, 11.6 left, yaw 55°

## 18. "place the red triangle into the bowl please"  (lamp, blinds closed)

- bowl centre: 10.2 fwd, 19.7 left
- red triangle: 14.7 fwd, 3.5 left, yaw 83°  ← target
- green brick: 21.7 fwd, 0.2 left, yaw 139°
- blue triangle: 22.9 fwd, 8.6 left, yaw 55°

## 19. "please put the object on your left in the bowl"  (bright daylight)

- bowl centre: 7.7 fwd, 17.2 left
- blue cube: 15.2 fwd, 2.0 left, yaw 148°
- green brick: 23.7 fwd, 1.4 left, yaw 136°
- yellow triangle: 23.5 fwd, 9.1 left, yaw 54°  ← target

## 20. "please put the yellow brick in the bowl"  (dim / evening daylight)

- bowl centre: 22.4 fwd, 5.5 left
- red brick: 12.1 fwd, 21.3 left, yaw 95°
- blue brick: 5.0 fwd, 26.0 left, yaw 50°
- yellow brick: 2.4 fwd, 15.4 left, yaw 70°  ← target
