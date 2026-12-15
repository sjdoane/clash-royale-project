"""Launch training.bc_train with the pocket fix, without editing training/. DEFAULT OFF per switch.

  CR_POCKET_MASK=1      install pocket_mask (WHERE mask opens the dead lane's pocket; read from obs)
  CR_POCKET_TABLE=      engine (default) | verified (runs/pocket_1126/verify/LEGAL_CELLS.json rule; the
                        coordinator's choice for the rebuilt anchor/clone and the restart)
  CR_POCKET_OVERLAY=1   hog_g2 only: BCDataset.open applies the label overlay (data/overlay/*.npz)
  CR_POCKET_REBUILT=1   the data root was rebuilt with pocket labels (DATA_SPEC.txt): mask on, no overlay
  CR_POCKET_WHERE_AT_LANDING=1
                        WHERE mask of a label row uses the tower state at the play's LANDING (implied by the
                        label: a troop label on rows 16-22 means that half's princess was dead when it landed)
                        OR-ed with the decision row's state. For the L0 clone only (no delay: it lands within
                        the same 5-tick grid step), recovering the rows where the guard kills the sim tower at
                        the human's play tick, after the grid row (reviewer: 13.4 % at L0). The coordinator's
                        decision-time rule stays for the lead-13 anchor (leave this off there).

The mask needs pocket labels (overlay or rebuilt root): an overlay label under the old mask is -inf and
is dropped by the isfinite filter (bc_train.py:444); the mask without the labels teaches "never the pocket".

With every switch unset this is exactly `python -m training.bc_train ARGS` (runpy, nothing patched).
With a switch set, training.bc_train is imported as a module, patched, and its main() called.
Spawn children (bc_train's noise pool) import this file as __mp_main__: everything runs under the
__main__ guard. Children get the mask only through the site hook (PYTHONPATH=training/fix/site);
they handle spells only, so it does not matter there.

Usage: .venv/bin/python training/fix/bc_pocket_launch.py --data ... --name ... (bc_train args)"""
import os
import runpy
import sys

FIX = os.path.dirname(os.path.abspath(__file__))


def _landing_bits(tile):
    """(N,) long: 1 if the label tile is on rows 16-22, cols 0-8 (LEFT pocket), 2 if cols 9-17, else 0."""
    import torch
    y, x = tile // 18, tile % 18
    inp = (y >= 16) & (y <= 22)
    return torch.where(inp, torch.where(x < 9, torch.ones_like(tile), torch.full_like(tile, 2)),
                       torch.zeros_like(tile)).long()


def main():
    sys.path.insert(0, FIX)
    sys.path.insert(0, os.path.join(FIX, "data"))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = os.environ.get
    mask_on = env("CR_POCKET_MASK", "0") == "1"
    overlay_on = env("CR_POCKET_OVERLAY", "0") == "1"
    rebuilt = env("CR_POCKET_REBUILT", "0") == "1"
    landing = env("CR_POCKET_WHERE_AT_LANDING", "0") == "1"
    if not (mask_on or overlay_on or rebuilt or landing):
        sys.argv = ["training.bc_train"] + sys.argv[1:]
        runpy.run_module("training.bc_train", run_name="__main__", alter_sys=True)
        return
    if overlay_on and rebuilt:
        raise SystemExit("CR_POCKET_OVERLAY is for hog_g2 only; a rebuilt root already has the labels")
    if mask_on != (overlay_on or rebuilt):
        raise SystemExit("CR_POCKET_MASK needs pocket labels: CR_POCKET_OVERLAY=1 (hog_g2) or CR_POCKET_REBUILT=1")
    if landing and not mask_on:
        raise SystemExit("CR_POCKET_WHERE_AT_LANDING needs CR_POCKET_MASK=1")
    from training import common as C  # noqa: F401
    import pocket_mask as P
    from training import bc_train as B
    P.install()
    if overlay_on:
        import apply_overlay
        from training import bcdata2 as D
        _open = D.BCDataset.open

        def _open_overlay(self, i, mmap=True, obs=True):
            s = _open(self, i, mmap=mmap, obs=obs)
            s.rows = apply_overlay.apply(s.name, s.rows)
            return s

        D.BCDataset.open = _open_overlay
    if landing:
        _fl = B.forward_losses

        def forward_losses(net, batch, what_h=10, what_on_when=True, *a, **k):
            sel, _slot, tile = B._what_rows(batch, what_h, what_on_when)
            rows = sel.nonzero().squeeze(1)
            P.set_landing_override(_landing_bits(tile[rows]) if rows.numel() else None)
            try:
                return _fl(net, batch, what_h, what_on_when, *a, **k)
            finally:
                P.set_landing_override(None)

        B.forward_losses = forward_losses
    print(f"bc_pocket_launch: mask {mask_on} table {P.TABLE}, overlay {overlay_on}, rebuilt {rebuilt}, "
          f"where_at_landing {landing}", flush=True)
    # sidecar for the restart's guard (run_g2_pocket_fresh.sh refuses a net trained without it)
    import json
    import time
    argv = sys.argv[1:]
    name = argv[argv.index("--name") + 1] if "--name" in argv else None
    data = argv[argv.index("--data") + 1] if "--data" in argv else None
    if name:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs/bc3", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "pocket.json"), "w") as f:
            json.dump({"CR_POCKET_MASK": int(mask_on), "CR_POCKET_TABLE": P.TABLE, "overlay": int(overlay_on),
                       "rebuilt": int(rebuilt), "where_at_landing": int(landing), "data": data,
                       "switch_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("CR_P")},
                       "engine": os.environ.get("CR_ENGINE"), "argv": argv,
                       "date": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    B.main(sys.argv[1:])


if __name__ == "__main__":
    main()
