# Published validation evidence

Overall result: **PASS**.

Run completed: `2026-09-22T08:14:56+00:00`.
Git HEAD/base commit: `423eac1c89977ee9b134c5e380895d2a2a6720f2`.
Working tree dirty at start: `True`.

The source hashes in [manifest.json](manifest.json) identify the tested working tree. These results are not attributed to a clean commit when changes were uncommitted.

| Command | Exit code | Result | Evidence |
| --- | ---: | --- | --- |
| pytest | 0 | 95 tests passed (PASS) | [transcript](pytest-stdout.txt) |
| contact | 0 | 91/91 checks (PASS) | [transcript](contact-stdout.txt), [report](contact-report.md) |
| world | 0 | 37/37 checks (PASS) | [transcript](world-stdout.txt), [report](world-report.md) |

Relevant source files unchanged during the complete run: `True`.

Package versions, platform, dependency-file hashes, Menagerie revision and asset hashes, exact commands, all exit codes, and each command's before/after source hashes are recorded in the manifest.

The contact and world JSON reports preserve individual checks and measured values. Full trajectories are generated locally at `results/validation-evidence/20260922T081031Z-6b2ab2b0`; regenerate them with `python scripts/publish_validation.py`.

Numerical simulator regressions, not calibration or validation against real blocks.
