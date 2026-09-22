# Fixed geometry and contact parameters

[fixed-world.json](../configs/fixed-world.json) exposes a fixed robot mounting,
tower pose, effective friction parameters, and the initial stability gate. Run it
with `fr-jenga run --config configs/fixed-world.json`; add `--viewer` to inspect it.
These values are nominal debugging settings, not measurements of wood.

`robot_base_position` is the world position in meters. `robot_base_quaternion`
uses unit quaternion order `[w, x, y, z]`. Changing the action's target or side
does not change either setting. `tower_xy`, `table_top`, and `tower_yaw` set the
tower's initial translation and yaw in radians. Assembly offsets are expressed
in this tower frame. Layers still alternate by 90 degrees. The logical side
labels refer to the tower axes; subsequent actions use the block's current
end-face direction. The table is centered on `tower_xy` and aligned with the
world axes. A fixed base can make an otherwise valid block action unreachable;
the robot feasibility filter rejects such approaches.

Each friction setting defines one material pair directly:

| Scene field | Contacts | Default `[sliding, torsional, rolling]` |
| --- | --- | --- |
| `block_block_friction` | Every block against every other block | `[0.4, 0.005, 0.0001]` |
| `block_table_friction` | Every block against table and floor | `[0.4, 0.005, 0.0001]` |
| `block_tool_friction` | Every block against capsule and FR3 tool bracket | `[0.3, 0.001, 0.0001]` |

Sliding friction is dimensionless; torsional and rolling coefficients have
length units, here meters. MuJoCo uses these to bound contact torque relative
to normal force. [MuJoCo contact dimensionality](https://mujoco.readthedocs.io/en/stable/computation/index.html#condim)
describes their meanings.

The generated MJCF contains explicit `<contact><pair .../></contact>` entries
with friction, `condim`, `solref`, and `solimp`. Individual geom friction no longer
determines these pair contacts. In particular, lowering table or tool sliding
friction below block sliding friction now changes the effective contact. This
also makes the default block/tool sliding value actually **0.3**, whereas the
earlier equal-priority geom combination produced 0.4.
[MuJoCo explicit pair reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#contact-pair)
and [combination rules](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)
describe the distinction.

The legacy fields `block_friction`, `table_friction`, and `pusher_friction` remain
optional input aliases for the corresponding rows above. They default to `null`.
When supplied, an alias takes precedence over the canonical field's default.
An alias and a different **nondefault** canonical value are rejected as ambiguous;
use only canonical names in new calibration files. `SceneConfig.effective_friction`
and scene metadata report the resolved values.

`contact_dimension` controls which coefficients can affect dynamics:

| Value | Active friction components |
| --- | --- |
| 1 | None |
| 3 | Sliding |
| 4 (default) | Sliding and torsional |
| 6 | Sliding, torsional, and rolling |

Fit only active components. Rolling friction is stored but does not affect a
dimension-4 experiment. Runtime `data.contact[i].friction` always holds five
entries, `[sliding, sliding, torsional, rolling, rolling]`, even when some are
inactive. Metadata records `contact_parameters.active_friction_components` and
the effective pair settings. Zero coefficients may be clamped by MuJoCo to its
small numerical minimum.

Before any action, all blocks must remain below the configured linear/angular
velocity limits and pose-change limits throughout `initial_settle_window`.
`initial_settle_min_time` prevents premature acceptance; `initial_settle_max_time`
bounds the attempt. A rejected assembly is recorded separately from action
failures, without proceeding to approach. The example sets a 0.25 s window,
1 mm/s linear speed, 0.01 rad/s angular speed, 0.05 mm position change and
0.001 rad orientation change, with a maximum of 5 s.

`pytest -q tests/test_friction.py` verifies actual `data.contact` coefficients
and solver properties. Independent physical fixtures also compare sliding at
0.05 and 0.7: the same force produces about 10.78 mm versus 0.008 mm of block/table
and block/block motion. A guided block pressed against a stationary physical
tool produces about 4.21 mm versus 0.020 mm of tangential slip. The latter fixture
constrains rotation to isolate sliding friction. These checks establish parameter
effect, not real-block calibration.

Explicit pairs bypass dynamic geom contact masks. A collision-disabled negative
control must disable the relevant pair constraints as well as geom masks.
