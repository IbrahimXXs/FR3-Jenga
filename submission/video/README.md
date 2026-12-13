# Demonstration video: sources and build

`submission/G4_Demo_Video.mp4` (3 min 59 s, 1920x1080, narrated, subtitles burned in; `captions.srt` holds the
same subtitles as a file).

## What is shown

| Part of the video | Source | Simulation or hardware |
| --- | --- | --- |
| Title, the single loop (one block from tool pick-up to the aligned block on top), the recovery clip | Recording of the layer-first session on the real robot (external camera, 15 fps) | **Hardware**, labelled REAL ROBOT with the playback speed of every piece |
| Close-up of the hand holding the push tool | `assets/broll/closeup_tool.mp4` | **Hardware** |
| Scan with the twin beside the wrist camera (used twice) | `results/scan-demo-real/demo.mp4` | **Both**: twin on the left, real wrist camera on the right |
| Reconstructed tower, the two imagined extractions | `assets/sim/twin_*.mp4`, rendered by `render_sim_clips.py` from the real scan `state_231.json` | **Simulation** (MuJoCo digital twin), labelled SIMULATION |
| Motion planning: RRT-Connect trees, shortened path, quintic trajectory | `assets/sim/plan_*.mp4`, rendered by `render_planning_control.py` in the planning world of the real cell | **Simulation**, labelled SIMULATION |
| Control: joint motion, tracking error and contact force with their limits | `assets/plots/control_real_push.mp4`, drawn by `render_planning_control.py` from the logged probe of the single loop | **Hardware data** (real log), labelled REAL ROBOT |
| Charts and result cards | `cards.py`, from `submission/results/` and the calibration fits | Derived from the logged data |

The single loop is the whole round of one block of layer 9 in session `lf1213`, in its real order and without
cuts; each piece is sped up by the factor shown on screen (4x to 40x) so that the narration can follow the robot.
In the simulation clips the gripper, the carry path and the withdrawing rod are drawn for display; the block
motion is the twin's rollout (`twostep.imagine_two_step`).

## People

A supervising operator starts the session and checks that the wrist-camera cable has no slack. Early in
development we sometimes stepped in while the uncertainties were being characterised; the final system
handles them by itself. The video says so in its last part.

## Narration and subtitles

`narration.txt` is the main script and `narration_planning.txt` the motion planning and control part, which
replaces the last sentence of the sixth paragraph of the main script. The voice is ElevenLabs "Jeremy - Casual
Guy Next Door" (model eleven_v4), stored as `assets/audio/narration_jeremy_v4.mp3` and
`assets/audio/narration_planning_v4.mp3`. `assets/audio/whisper_words.json` holds the word timings
used to place the subtitles and to pause the narration where the robot needs more time; `timeline.json` lists
when every sentence starts in the finished video.

## Build

```bash
python scripts/summarize_sessions.py                 # the numbers on the cards
python submission/video/render_sim_clips.py          # twin clips (MuJoCo, about 3 min)
python submission/video/render_planning_control.py   # planning clips and the control plot
python submission/video/build_video.py               # segments, retimed narration, subtitles, final encode
```

`build_video.py` needs an `ffmpeg` with libx264 and the `subtitles` filter, the session recording at
`Resources/session_lf1213.mp4` (2.9 GB, kept outside the repository) and the files above. Intermediate
segments go to `submission/video/build/`.
