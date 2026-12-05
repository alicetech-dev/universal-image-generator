# Universal Image Generator

An **SDXL batch runner** that loads the base model **once** and keeps it in memory, then processes any number of jobs from JSON without restarting. Built to run on a **6 GB laptop GPU**.

## Features

- Persistent pipeline (diffusers `StableDiffusionXLPipeline`, SDPA attention, VRAM fragmentation tuning).
- Jobs from a JSON array, each with its own prompt, negative prompt, steps, CFG, size, seed and output name.
- Single-prompt mode from the CLI.
- **Camera-angle matrix:** generates variations of the same character from different angles and composes them into a grid (e.g. `--grid 2x3`): useful for character sheets and 3D reference.

## Usage

```bash
python universal_image_generator_template.py --prompt "masterpiece, 1girl, ..." --output out.png
python universal_image_generator_template.py --jobs camera_matrix.json
python universal_image_generator_template.py --matrix --prompt "masterpiece, 1girl, ..." --grid 2x3
```

```json
[
  {"prompt": "masterpiece, 1girl, eye level shot", "steps": 25, "cfg": 5.5,
   "width": 1024, "height": 1536, "seed": -1, "output": "angle_eye_level.png"}
]
```

---
Made by [alicetech-dev](https://github.com/alicetech-dev).
