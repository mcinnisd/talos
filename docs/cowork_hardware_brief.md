# Cowork brief: SO-ARM 101 sourcing research

Paste this into Cowork.

---

I'm building one **SO-ARM 101 follower arm plus a leader arm** (the leader records teleop demonstrations) for a controls practicum. Hardware bring-up is **Nov 30, 2026**. I'm away Oct 23 – Nov 8, so parts must be ordered by about **Oct 20**. I'm in the US.

Starting points:
- BOM and vendor list: https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts and #kits
- Print-service guide: https://github.com/TheRobotStudio/SO-ARM100/blob/main/3DPRINT.md

Please research and put the results in a comparison table (price incl. shipping, delivery estimate, in stock?, link):

1. **Complete kits, US-shippable**: PartaBot, ForgeMotion Labs (site + Amazon), Seeed Studio, WowRobo, others. For each, say whether it is assembled, electronics only, or includes printed parts. Also say whether it includes the leader, and which motor voltage it uses.
2. **DIY parts**: Feetech STS3215 servos. Follower: 6× 1/345 (C001). Compare the 7.4 V and 12 V versions. Leader: 3× C046 + 2× C044 + 1× C001. Also the Waveshare bus servo board, the power supply (5 V vs 12 V 5 A+), USB-C cable and clamps. Include Alibaba lead times.
3. **Printed parts**: Craftcloud3d quote for the follower from `STL/SO101/Individual/`, PLA+, 20% infill. Also the Seeed "printed enclosure" option and local print-on-demand options.
4. **Recommendation**: cheapest path and fastest path that land before Nov 1. Flag anything backordered.
5. **Wrist camera (required)**: a 32×32 mm USB UVC camera module (≥720p/30 fps) for the **Hex-Nut wrist mount**: https://github.com/TheRobotStudio/SO-ARM100/tree/main/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module. Compare the innomaker module upstream links with alternatives on FOV, cable length and Linux/macOS UVC support. Also: M3×8 screws + M3 hex nuts, and printing the mount STL (40% infill) along with the arm parts.

6. **Scene camera (required)**: a fixed USB UVC webcam, ≥720p/30 fps, fixed focus preferred, ≥70° field of view, plus a clamp or small tripod to mount it rigidly over the workspace. Compare 2–3 options on macOS/Linux UVC support and price.

Don't order anything. Just report back.
