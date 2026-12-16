# Team Dataset Collection Guide (You, Renzzo, and Sean)

Our goal is to collect **~600–720 clean indoor frames** across **12 distinct video sessions (4 videos per person, ~25–30 minutes of filming each)** so our pre-trained `SegFormer-B0` model generalizes reliably across robot ankle-height angles, floor reflections/shadows, moving people, thin/low obstacles, and unseen rooms.

---

## 4 Mandatory Filming Rules (Everyone Must Follow!)

1. **Camera Height (~10–15 cm off the ground):** Hold your phone near ankle height (or rest it on a small box/book), tilted *very slightly* downward so **~50–60% of the screen shows the floor**. Do **not** film from standing height.
2. **Landscape (Sideways) ONLY:** Never shoot vertical/portrait videos.
3. **Normal `1×` Lens:** Do not use `0.5×` ultra-wide, Portrait Mode, or Night Mode.
4. **Move Slowly & Steadily:** Record **20–30 seconds** per video, walking slowly like a robot car. Pause ~1 second when close to an obstacle (~20 cm) and at medium distance (~60 cm).

**How to share videos:** Upload raw files to **Google Drive** (or send as an uncompressed **File** — avoid Messenger/WhatsApp video compression).

---

## Team Task Split (4 Videos Each = 12 Videos Total)

### 1. You — *Hallways, Lighting & Floor Transitions (4 Training Videos → ~200–240 frames)*
1. `hallway_glare.mp4` (~25s): Open hallways, doorways, walls straight-on and at 45° corners, **shiny tile floor glare/reflections**.
2. `dim_shadows.mp4` (~25s): Dim hallway/room with **dark shadows across open floor** and bright backlit windows/doors.
3. `corners_doors.mp4` (~25s): **Closed/half-open doors, sharp 90° hallway corners, narrow doorways, and wall baseboards**.
4. `floor_transitions.mp4` (~25s): **Floor texture changes** — tile-to-carpet edges, rugs/doormats, floor strips, patterned tiles (teaches the car it *can* cross safe floor changes).

**Pipeline tasks:**
- Drop all 12 team videos into `data/raw_videos/`.
- Run `python scripts/extract_frames.py --input data/raw_videos --sample-fps 2.5 --max-frames 60` and `python scripts/auto_label.py`.
- Review your 4 sessions with `python scripts/review_masks.py --session <session_name>`.
- Run `prepare_splits.py` (automatically routes `val_*` → validation, `test_*` → test, all others → train), `train.py`, `evaluate.py`, and `export_onnx.py`.

### 2. Renzzo — *Furniture, Clutter & Tricky Obstacles (4 Training Videos → ~200–240 frames)*
1. `chairs_tables.mp4` (~30s): Weave slowly around/under **chair legs, table legs, desks**, and **narrow passable gaps** (~40–60 cm wide between obstacles).
2. `clutter.mp4` (~30s): Everyday objects on the **Left, Center, and Right** at close (~20 cm), medium (~60 cm), and far (~1.5 m): **shoes, backpacks, cardboard boxes, water bottles, trash bins, cables/power strips**.
3. `moving_people.mp4` (~25s): **Dynamic obstacles** — someone walking across, stepping in front, or standing in a hallway (legs/shoes at varied angles and distances).
4. `low_camouflaged.mp4` (~25s): **Hard low/similar-color obstacles** — flat cardboard boxes, dark shoes on dark floor, light objects on light tiles, slippers, extension cords, low bags.

**Review task:**
- Touch up auto-generated masks for his 4 sessions (making sure thin chair legs, cables, and low shoes stay marked **red = obstacle**).

### 3. Sean — *Unseen Validation & Blind Test Rooms (2 Val + 2 Blind Test Videos → ~200–240 frames)*
*(All 4 videos MUST be in rooms/hallways separate from You & Renzzo's training rooms!)*
1. `val_room.mp4` (~25s → **Validation**): Separate room/corridor with mixed clear floor, walls, chairs, and clutter.
2. `val_clutter_glare.mp4` (~25s → **Validation**): Second separate area with chairs/bags plus floor glare and shadows.
3. `test_unseen.mp4` (~25s → **Blind Test**): Completely unseen room/hallway (different floor/lighting) + floor transitions and stairs/steps (stay safe; stairs must be marked **red = obstacle**!).
4. `test_obstacle_course.mp4` (~30s → **Blind Test**): A **mini indoor obstacle course** in an unseen room — weaving slowly past 5–6 mixed obstacles (chair, bag, box, shoes, wall corner) to test real steering accuracy!

**Review & QA task:**
- Carefully clean masks for his 4 sessions (especially `test_unseen` and `test_obstacle_course`, since these measure your honest final accuracy!).
- Review `runs/segformer_b0_indoor_floor/eval/` outputs (Before-vs-After IoU, False-Safe Rate, Steering Confusion Matrix, Error Grid) for your project report & presentation.

---

## Mask Review Controls (`scripts/review_masks.py`)
- **Left-click drag:** Paint **Green = Safe Floor**
- **Right-click drag:** Paint **Red = Obstacle**
- **`[` / `]`:** Shrink / grow brush size
- **`U`:** Undo last stroke
- **`O`:** Toggle overlay opacity
- **`Space` / `Enter`:** Save & next image
- **`P`:** Previous image
- **`D`:** Discard blurry/bad frame (reversible)
- **`Q` / `Esc`:** Save & quit (prints `--start-index` so you can resume anytime)
