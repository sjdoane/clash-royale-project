"""build/imit_launch.py plus CR_IMIT_BADWHAT=1 (imit_timing agent, 2026-11-26; C5 only).

imit_launch.py is NOT changed (C3 / C4 of the running queue call it): this file patches one more thing in this
process and then runs imit_launch.py as __main__, which applies CR_IMIT_INFLIGHT / BADKEEP / AFFORD as before.

  CR_IMIT_BADWHAT=1  (needs CR_IMIT_BADKEEP=1) a kept bad play (t_when 1, t_w_slot >= 0, t_w_tile -1: the only
                     positive WHEN rows with no tile, see delay_diag/test_badwhat.txt) also counts as a WHAT row
                     with the person's slot (t_w_slot). WHERE still skips it (tile -1): bc_train.forward_losses
                     is wrapped; the original runs unchanged and only parts["what"] (and the total, by
                     W["what"] * the difference) are recomputed over  legal | legal_badwhat. Rows the
                     affordability mask blocks are dropped like any WHAT row (bc_train.py:436).
                     Only with what_on_when (bc_train's default; a WHEN-positive row is a WHAT row).
With CR_IMIT_BADWHAT unset this is imit_launch.py exactly (nothing patched here).
Writes runs/bc3/NAME/imit_badwhat.json. Spawn children import this file as __mp_main__: all under the guard."""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (training/fix/..)
HERE = os.path.dirname(os.path.abspath(__file__))


def badwhat_rows(batch, mask, hs):
    """(rows, slot) of the kept bad plays as WHAT rows: positive WHEN, a slot, no tile, slot legal."""
    import torch
    x = (batch["t_when"] == 1) & (batch["t_w_slot"] >= 0) & (batch["t_w_tile"] < 0)
    s = batch["t_w_slot"].clamp(min=0, max=hs - 1)
    return x & mask[:, :hs].gather(1, s.unsqueeze(1)).squeeze(1), s


def make_forward_losses(orig, B, log_every=0):
    """log_every > 0: print the running WHAT-row counts (today's rows, + kept bad plays) every log_every calls."""
    import torch.nn.functional as F
    cnt = {"calls": 0, "what_today": 0, "what_badwhat": 0}

    def forward_losses(net, batch, what_h=10, what_on_when=True, weights=None, detail=False, **kw):
        total, parts, d = orig(net, batch, what_h=what_h, what_on_when=what_on_when, weights=weights,
                               detail=True, **kw)
        if what_on_when:
            hs = net.hand_size
            bw, s = badwhat_rows(batch, d["mask"], hs)
            legal = d["legal"] | bw
            slot_c = d["slot"].clamp(min=0)
            slot_c = slot_c.where(~bw, s)          # bw rows are WHEN rows: d["slot"] is t_w_slot there already
            new = B._mmean(F.cross_entropy(d["o"]["what"], slot_c, reduction="none"), legal)
            W = dict(B.LOSS_W, **(weights or {}))
            total = total + W["what"] * (new - parts["what"])
            parts = dict(parts, what=new)
            d = dict(d, legal_badwhat=bw, legal_with_badwhat=legal)
            if log_every and not detail:
                cnt["calls"] += 1
                cnt["what_today"] += int(d["legal"].sum())
                cnt["what_badwhat"] += int(bw.sum())
                if cnt["calls"] == 1 or cnt["calls"] % log_every == 0:
                    print(f"imit_launch_bw: {cnt['calls']} batches, WHAT rows today {cnt['what_today']:,} "
                          f"+ kept bad plays {cnt['what_badwhat']:,} "
                          f"(+{100.0 * cnt['what_badwhat'] / max(cnt['what_today'], 1):.2f} %)", flush=True)
        if not detail:
            return total, parts
        return total, parts, d

    forward_losses.__wrapped__ = orig
    return forward_losses


def install_badwhat():
    sys.path[:0] = [REPO]
    from training import bc_train as B
    B.forward_losses = make_forward_losses(B.forward_losses, B, log_every=int(os.environ.get("CR_IMIT_BADWHAT_LOG", "500")))


if __name__ == "__main__":
    badwhat = os.environ.get("CR_IMIT_BADWHAT", "0") == "1"
    if badwhat:
        if os.environ.get("CR_IMIT_BADKEEP", "0") != "1":
            raise SystemExit("CR_IMIT_BADWHAT=1 needs CR_IMIT_BADKEEP=1")
        install_badwhat()
        import json
        import time
        argv = sys.argv[1:]
        name = argv[argv.index("--name") + 1] if "--name" in argv else None
        if name:
            d = os.path.join(REPO, "runs/bc3", name)
            os.makedirs(d, exist_ok=True)
            json.dump({"badwhat": 1, "launcher": os.path.abspath(__file__), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "argv": argv}, open(os.path.join(d, "imit_badwhat.json"), "w"), indent=1)
    print(f"imit_launch_bw: badwhat {badwhat}", flush=True)
    runpy.run_path(os.path.join(HERE, "imit_launch.py"), run_name="__main__")
