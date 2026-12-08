# LinkedIn post draft (P5). All numbers match 05_classical/results.json, 06_ai/results.json and 07_drift/results.json.

---

**GPS can't find a pallet on the 4th shelf. Can 5G/6G radio plus AI?** 📦📡

I built a digital twin of a fictional 120 × 60 m warehouse (6 high-bay rack pairs, 3,400 pallets of cardboard, metal and
bottled goods), ray-traced it with NVIDIA's open-source **Sionna RT**, and tried to locate IoT tags from their radio
signals alone. 8 ceiling access points, 3.7 GHz, tested on 1,804 tag positions in aisles the models never saw.

1️⃣ **No single method wins.**
• Angle of arrival is excellent when a tag can see 3 or more access points directly: **0.36 m** median. That's the 6G
sub-metre target.
• But 73% of tags can't. They sit between steel racks or deep between back-to-back rows.
• The AI (a small CNN + transformer, 0.44 M parameters) has the best worst case: **8.5 m** at the 90th percentile vs
9.5 m for angle of arrival, and half the error deep between racks (16 m vs 31 m).
• Timing-based TDoA struggled (24 m p90). Two rows of ceiling APs give poor geometry, and the first path to arrive
is often a reflection off rack steel.

2️⃣ **Shelf level is the unsolved part.** With every access point hanging at the same height, the AI picks the
right shelf level only 27% of the time (chance is 20%). If I did this for real, my first change would be a few
access points low on the walls.

3️⃣ **The surprise: warehouse changes didn't hurt.** I moved 30% of the pallets, added a rack pair, then parked
forklifts in the aisles, and re-ray-traced each day. The day-0 AI stayed within 0.3 m of its original accuracy.
Few-shot retraining, a label-light update (40 anchors plus forklift paths) and even a full re-survey changed
little. In this setup the error comes from geometry, not from the layout details. So I can't claim the
"self-adapting AI" story here, and I'm not going to.

Why it matters: 6G targets sub-metre positioning for industrial IoT. Simulation says the AP layout matters more
than the model. A twin like this lets you find that out before drilling holes in a ceiling.

⚠️ Simulation only: fictional warehouse, bulk-material approximations of goods, ideal tag antenna, no measurements.

#6G #IoT #IndoorPositioning #NVIDIA #Sionna #DigitalTwin #AIRAN #Blender #SanDiego

---

Image: 09_figures/fig1_cdf.png. Carousel: fig2_conditions, fig3_error_map, fig4_drift. Video:
10_video/p5_warehouse_positioning_real.mp4.
