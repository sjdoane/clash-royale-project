"""Engine-free rules for running NetV3 (training/net_v3.py) checkpoints in the live driver.

driver.py does the loading and wiring; these rules are tested in eval/test_policy_v3.py.
A v3 checkpoint has arch 'v3' and no `deck` key (the training deck is
training/common.HOG26_DECK, which must equal the driver's TRAIN_DECK). Its input is the
current engine's observation plus the observation v2 tail, and the card choice is three
heads: WHEN (a play-now coin), WHAT (which slot) and WHERE. Its metadata gives `names`,
`decision_ticks` and `obs_dim`.

For v3 the tail is on with the checkpoint's `names`, and the tactical officer, solvency
gate and leak floor are off unless their flags are given: the network learned placement
and timing from human play and was never trained with them.

--greedy takes the most likely card and cell but leaves WHEN a coin at the trained
probability, since the argmax of a coin that says "play" with p < 0.5 on most decisions
is "never play".

Plays in flight: live, a card stays in its slot for about half a second after the
placement is issued, so `inflight_obs` shows it the way the simulator's actuation delay
does (cost 0, elixir already paid).
"""
from __future__ import annotations

import math

V1, NET_V2, V3 = "v1", "net_v2", "v3"
#: WHEN bias that makes sigmoid() exactly 1.0 in float32 (the --leak-floor force)
FORCE_PLAY_BIAS = 1.0e4


class V3Error(ValueError):
    """A v3 checkpoint cannot be run the way this process was started."""


def arch(blob) -> str:
    """'v3', 'net_v2' or 'v1' for a checkpoint blob, by `arch` or else by its state dict keys."""
    if not isinstance(blob, dict):
        return V1
    a = blob.get("arch")
    if a == V3:
        return V3
    state = blob.get("model", blob)
    if a == NET_V2 or (isinstance(state, dict) and "board.stem.weight" in state):
        return NET_V2
    return V1


def parse_deck(text) -> list[int]:
    """Parse a deck string such as training/common.HOG26_DECK ('125,168,...') into ints."""
    if isinstance(text, (list, tuple)):
        return [int(v) for v in text]
    return [int(v) for v in str(text).replace(" ", "").split(",") if v]


def check(blob, *, path="checkpoint", engine_gen2, engine="", obs_v2="auto", names=None,
          driver_deck=None, train_deck=None) -> None:
    """Raise V3Error, saying what to change, if a v3 checkpoint cannot run as started.

    That is when the engine it was trained on is not selected, the tail is forced off,
    the tail names differ from training, or the driver's deck differs from the training
    deck. `names` is the --obs-v2-names flag (None when not given); `train_deck` stands
    in for the `deck` key a v3 checkpoint does not carry.
    """
    if arch(blob) != V3:
        raise V3Error(f"{path}: not a v3 checkpoint")
    if not engine_gen2:
        raise V3Error(
            f"{path}: a v3 checkpoint needs the current engine, and this process "
            f"runs {engine or 'the pinned engine'}. Start it with "
            f"CR_ENGINE=<repo>/engine (and run from $CR_ENGINE/perception)")
    if obs_v2 == "off":
        raise V3Error(
            f"{path}: this checkpoint was trained on the observation v2 tail "
            f"({blob.get('obs_dim')} floats = {blob.get('base_obs_dim')} + tail); --obs-v2 off "
            f"would feed it a shorter observation. Drop --obs-v2 off")
    trained = blob.get("names")
    if names is not None and trained is not None and names != trained:
        raise V3Error(
            f"{path}: --obs-v2-names {names} but the checkpoint was trained with opponent "
            f"names '{trained}'. Drop the flag (the checkpoint's value is used) or pass "
            f"--obs-v2-names {trained}")
    deck = blob.get("deck") or train_deck
    if driver_deck is not None and deck is not None and parse_deck(deck) != list(driver_deck):
        raise V3Error(
            f"{path}: trained on deck {parse_deck(deck)} "
            f"({'checkpoint' if blob.get('deck') else 'training/common.HOG26_DECK'}) but the "
            f"driver plays {list(driver_deck)}")


def settings(kind, blob=None, *, names=None, leak_floor=None, tactical_loop=True,
             tactical_officer=False, pending_mask="auto", play_watch=True) -> dict:
    """What the driver runs with, from the checkpoint kind and the flags given (None = not given).

    v1 and net_v2 keep the old defaults; v3 follows the module docstring.

    names           opponent names in the observation v2 tail
    leak_floor      0 = off
    tactical        the tactical officer (and with it the base class's gate)
    pending_mask    plays in flight shown as in the simulator
    """
    v3 = kind == V3
    out = {
        "names": names if names is not None else ((blob or {}).get("names") if v3 else None) or "spells",
        "leak_floor": float(leak_floor) if leak_floor is not None else (0.0 if v3 else 10.0),
        "tactical": bool(tactical_officer) if v3 else bool(tactical_loop),
    }
    if pending_mask not in ("auto", "on", "off"):
        raise ValueError(f"pending_mask {pending_mask!r}")
    want = pending_mask == "on" or (pending_mask == "auto" and v3)
    if pending_mask == "on" and not play_watch:
        raise V3Error("--pending-mask on needs the play watch (drop --no-play-watch): it is what "
                      "knows which placements are still in flight")
    out["pending_mask"] = bool(want and play_watch)
    out["pending_mask_lost"] = bool(want and not play_watch)    # auto, but nothing to read it from
    return out


def sampling(kind, *, temp=1.0, greedy=False, when_temp=None, when_bias=None) -> dict:
    """Turn the sampling flags into how the driver samples.

    Returns {"patch": None | "argmax" | "tempered", "patch_temp": T,
             "set_sampling": None | kwargs for NetV3.set_sampling, "note": str}.

    v1 / net_v2: the driver patches torch's Categorical (argmax for --greedy, else
    logits / T); these networks have no WHEN head, so --when-temp / --when-bias are
    refused. v3: temperatures are set inside the net, so the Categorical is never
    patched for temperature (that would apply --temp twice). --greedy is argmax for
    WHAT and WHERE only; WHEN stays the net's own coin.
    """
    wt = 1.0 if when_temp is None else float(when_temp)
    wb = 0.0 if when_bias is None else float(when_bias)
    if kind != V3:
        if when_temp is not None or when_bias is not None:
            raise V3Error("--when-temp / --when-bias shape the WHEN head, which only a v3 "
                          "checkpoint has")
        if greedy:
            return {"patch": "argmax", "patch_temp": 1.0, "set_sampling": None,
                    "note": "argmax of the card and cell logits"}
        if temp != 1.0:
            return {"patch": "tempered", "patch_temp": float(temp), "set_sampling": None,
                    "note": f"card and cell logits / {temp:g}"}
        return {"patch": None, "patch_temp": 1.0, "set_sampling": None, "note": "sampled at 1"}
    if not greedy and not temp > 0:
        raise V3Error(f"--temp {temp:g}: a v3 checkpoint needs a temperature > 0 "
                      f"(--greedy is the argmax of WHAT and WHERE)")
    if not wt > 0:
        raise V3Error(f"--when-temp {wt:g}: must be > 0 (there is no greedy WHEN: it would "
                      f"never play)")
    if not math.isfinite(wb):
        raise V3Error(f"--when-bias {wb}: must be finite")
    t = 1.0 if greedy else float(temp)
    return {"patch": "argmax" if greedy else None, "patch_temp": 1.0,
            "set_sampling": {"what_temp": t, "where_temp": t, "when_temp": wt, "when_bias": wb,
                             "when_internal": True},
            "note": (f"WHAT / WHERE {'argmax' if greedy else f'temperature {t:g}'}; WHEN a coin at "
                     f"sigmoid((w + {wb:g}) / {wt:g})")}


def blocked_slots(in_flight, hand_names=None) -> dict:
    """{slot: debit} for the hand slots that hold a card already on its way.

    `in_flight`: (slot, card name or None, cost or None) per issued placement not
    yet landed or given up (PlayWatch.in_flight()). A slot whose card in
    `hand_names` differs from the played card is not blocked: the play has landed.
    debit is True when the cost was not booked anywhere (a dry run), so the
    observation must pay it; False when the driver's elixir already has it off.
    """
    out = {}
    for slot, card, cost in in_flight:
        slot = int(slot)
        if not 0 <= slot < 4:
            continue
        if hand_names is not None and card not in (None, "?") and slot < len(hand_names) \
                and hand_names[slot] != card:
            continue
        out[slot] = out.get(slot, False) or cost is None
    return out


def inflight_obs(obs, spatial_size, blocked) -> list:
    """Apply training/reward.py inflight_obs to a live observation, in place.

    Each blocked slot's cost scalar is set to 0 (net.affordability_mask then refuses
    it) and, where `blocked[slot]` is true, the cost comes off the elixir scalar.
    Elixir and costs are /10 in the observation. Returns [(slot, cost)].
    """
    s = int(spatial_size)
    done = []
    for slot in sorted(blocked):
        cost = float(obs[s + 1 + slot])
        if blocked[slot]:
            obs[s] = max(0.0, float(obs[s]) - cost)
        obs[s + 1 + slot] = 0.0
        done.append((slot, round(cost * 10.0, 2)))
    return done


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _softmax(xs, temp=1.0):
    fin = [x / temp for x in xs if x != float("-inf")]
    if not fin:
        return [0.0] * len(xs)
    m = max(fin)
    es = [0.0 if x == float("-inf") else math.exp(x / temp - m) for x in xs]
    z = sum(es)
    return [e / z for e in es]


def card_probs(when, what, has_legal, knobs=None) -> dict:
    """The distribution a v3 decision is drawn from, for the log, from the raw heads
    (NetV3.heads) and the sampling knobs in force:
        p_play  sigmoid((when + when_bias) / when_temp), 0 with nothing playable
        what    softmax(what / what_temp) over the hand (0 where not playable)
        p       [p_play * what..., 1 - p_play]: the five-way row the driver's
                log and overlay read (last = hold)"""
    k = knobs or {}
    if not has_legal:
        return {"p_play": 0.0, "what": [0.0] * len(what), "p": [0.0] * len(what) + [1.0]}
    p_play = _sigmoid((float(when) + float(k.get("when_bias", 0.0))) / float(k.get("when_temp", 1.0)))
    w = _softmax([float(x) for x in what], float(k.get("what_temp", 1.0)))
    return {"p_play": p_play, "what": w, "p": [p_play * x for x in w] + [1.0 - p_play]}


def ability_prob(logits2) -> float:
    """P(activate) of one ability head's (wait, activate) logits."""
    return _softmax([float(logits2[0]), float(logits2[1])])[1]


def decision_record(probs, hand_names, *, ability=None, pending=(), knobs=None, obs_len=None,
                    forced=False) -> dict:
    """The `v3` block of a perception.jsonl decision row."""
    order = sorted(range(len(probs["what"])), key=lambda i: -probs["what"][i])
    return {
        "p_play": round(probs["p_play"], 4),
        "what": [[hand_names[i] if i < len(hand_names) else "?", round(probs["what"][i], 3)]
                 for i in order if probs["what"][i] > 0.0],
        "ability": ability,
        "pending": [list(p) for p in pending],
        "forced_play": bool(forced),
        "sampling": dict(knobs or {}),
        "obs_len": obs_len,
    }
