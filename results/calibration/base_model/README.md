# Base model (fixed)

`belief.json` is the model every new extraction session starts from (operator, 2026-11-18). It was frozen from the living
model at the end of 2026-11-18: the per-block calibration (fit_position_all), updated by every real probe up to then and by the
operator's corrections of 2026-11-18 (blocks 13/27 0.6 mm, 6/13 1.5 mm, 36/73 and 9/18 0.55 mm deficits, by home place in state_170).

- A session copies it to `results/extraction/<session>/belief.json`; probes in that session update only that copy (a wrapper restart
  in the same session continues it). This file is never written by a run.
- The values belong to the numbered physical blocks (the tower is always rebuilt in the calibration order, checked by `--new-tower`).
- `--model original` starts from the original calibration fit instead; `--model live` uses and updates results/calibration/live_model/.
