# Engine patches

These are the simulator changes as they were developed, one file per change. They are **already
applied** on the engine fork ([sjdoane/ClashRoyaleAi](https://github.com/sjdoane/ClashRoyaleAi)), which
is the `engine/` submodule, so you do not need to apply anything. The submodule follows branch
`gen2-patches-0092-0093`: `gen2` plus one commit per patch for 0083-0093. Its tree is the source of
the final run's simulator build (gen2_n). They are kept here so each change can be read
on its own. Each change is also one commit on that branch, and its notes are in the fork's
`.claude/CLAUDE.md` and `perception/UPSTREAM_REQUESTS.md`.

- `0001-0003` (this folder) and `pending/0004-0019`: the baseline fixes (the first commit on `gen2`).
- `pending/0030-0060`, `0080-0082`: one change each (thrown-spell flight, first-hit timing, body sizes and masses, bridge crossing, ...).
- The tag `gen2-data` (patch 0046) is the engine the behaviour-cloning datasets were built with.
- `pending/0083-0093`: one commit each on the fork branches `gen2-patches-0083-0087`, `-0088-0091` and `-0092-0093`.
  From 0088 on, new mechanics are runtime switches (`CR_P0088=<comma list>`, default off, bit-identical when off).
  The final run uses 30 of them (`scripts/sim_env.txt`). 0092: Electro Giant reflect, Earthquake on buildings,
  Skeleton Barrel container, King Tower slide. 0093: the Log in real rows, tower reach, splash to
  the body surface, Balloon death fuse, spells reaching jumpers on the bridge, evolved Cannon barrage.
