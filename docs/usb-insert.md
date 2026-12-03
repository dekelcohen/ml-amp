# USB insertion in Robosuite

`usb-insert` is AMP's opt-in Robosuite/MuJoCo insertion corpus, not part of the
official CaP-Gym benchmark. It uses standard AMP observations, actions, harnesses,
and grading; no Genesis install is needed.

Set up the Robosuite interpreter and CaP-X checkout as in
[CaP-Gym setup](capgym.md). Only the Robosuite environment is needed; skip
the LIBERO and BEHAVIOR setup.

```bash
amp eval capgym --corpus usb-insert --task usb_insert --episodes 3 \
  --harness amp1_basic --model MODEL --output runs/usb-insert
```

| Task | Part |
|---|---|
| `usb_insert` | USB-A |
| `usb_c_insert` | USB-C |
| `hdmi_insert` | HDMI |
| `peg_insert` | Square peg |

Omit `--task` to run all four. `--episodes N` runs episodes 0 through N−1
(default: one). Episode 0 is the reference layout. Positive episode IDs
are seeds for port face, heading, lateral placement, optional distractor,
and plug yaw. Use `--layouts 0 17` instead of `--episodes` to select exact
layouts. Reuse the same output directory and arguments to resume.

Successful insertion is graded against the target cavity's depth and lateral
tolerance. The harness sees RGB-D and robot proprioception, not target pose
or contact forces. Geometry and thresholds follow the source task, but contact
dynamics and controller behavior are MuJoCo-specific. Touch-guided control is
not part of this integration.

Layout and grading are based on
`language-models-trajectory-generators@8c51d55:sim_envs/genesis/usb.py`.
See the [source MIT notice](../src/amp/robots/capgym/usb_source_license.txt).
This port uses generated geometry, not the original meshes.
