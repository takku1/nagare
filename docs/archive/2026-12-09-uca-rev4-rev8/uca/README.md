# Archived modules (rev6–rev8)

`construct.py`, `fabric_token.py` and `fabric_torch.py` were moved here on 2026-12-09 during the rev11 hygiene pass. No live test or experiment imports them; only the archived scripts in `../experiments/` do. To rerun one of those, copy the script into `uca-tests/experiments/` and these modules into `uca-tests/uca/` (they import `uca.fabric` and `uca.core`, which stay live).
