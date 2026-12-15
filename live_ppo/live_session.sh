#!/bin/bash
# Run one live session: pause a running PPO trainer for the whole session, pick
# the engine the checkpoint was trained on, and start play_live.py with the
# standard driver flags (including --tap-mode drag). ./live calls this.
#
#   live_ppo/live_session.sh --checkpoint CKPT          # dry run (no taps)
#   live_ppo/live_session.sh --checkpoint CKPT --act    # real taps
#
# Extra arguments go to play_live.py after the defaults, so they win.
# Passing --driver-flags replaces the standard driver flags below.
#
# The trainer ("training.ppo_pool" and its child processes) is paused with
# kill -STOP so it does not compete for the CPU, and resumed with kill -CONT by an
# EXIT/INT/TERM/HUP trap, or by a watchdog if this script is killed with -9.
# Nothing is ever killed.

cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
PATTERN="^[^ ]*python[^ ]* -m training[.]ppo_pool"
LOCK="$ROOT/runs/live/.live_session.lock"

# Engine per checkpoint (live_ppo/engine_pick.py): the checkpoint that play_live.py
# will load (the last --checkpoint in the arguments) names the engine and CR_P0088
# switches it was trained with, in the launch.txt of its folder. Without a launch.txt
# the engine is CR_LIVE_ENGINE and CR_P0088 is left as the caller set it. If the
# caller sets them to something other than the launch.txt values, the session
# refuses. This is checked before anything is paused; the driver repeats the check
# on the engine it loads.
CKPT=$(ls -t "$ROOT"/runs/g2_ppo_s2r/snapshots/ep*.pth 2>/dev/null | head -1)
EFF=$CKPT; prev=""
for a in "$@"; do
    [ "$prev" = "--checkpoint" ] && EFF=$a
    case $a in --checkpoint=*) EFF=${a#--checkpoint=} ;; esac
    prev=$a
done
PICK=$("$ROOT/.venv/bin/python" "$ROOT/live_ppo/engine_pick.py" --shell "$EFF") || {
    echo "live_session: refusing to start: no engine for checkpoint $EFF (reason above). Nothing was paused."
    exit 1
}
eval "$PICK"
if [ "$PICK_KIND" = run ]; then
    LIVE_ENGINE=$PICK_ENGINE
    export CR_P0088=$PICK_P0088
else
    LIVE_ENGINE="$ROOT/${CR_LIVE_ENGINE:-build/gen2_c/engine}"
fi

mkdir -p "$ROOT/runs/live"
if ! mkdir "$LOCK" 2>/dev/null; then
    other=$(cat "$LOCK/pid" 2>/dev/null)
    if [ -n "$other" ] && kill -0 "$other" 2>/dev/null; then
        echo "live_session: another live session is running (pid $other); not starting a second one."
        exit 1
    fi
    rm -rf "$LOCK"; mkdir "$LOCK" || exit 1          # stale lock from a dead session
fi
echo $$ > "$LOCK/pid"

# trainer + all its descendants
descendants() { local c; for c in $(pgrep -P "$1"); do echo "$c"; descendants "$c"; done; }
PIDS=""
for p in $(pgrep -f "$PATTERN"); do
    PIDS="$PIDS $p $(descendants "$p" | tr '\n' ' ')"
done
PIDS=$(echo $PIDS)

resume() {
    [ -n "$PIDS" ] && kill -CONT $PIDS 2>/dev/null
}
report() {
    if [ -n "$PIDS" ]; then
        echo "live_session: trainer resumed:"
        ps -o pid=,stat=,etime=,command= -p "$(echo $PIDS | cut -d' ' -f1)" | cut -c1-110
        local stopped
        stopped=$(ps -o stat= -p "$(echo $PIDS | tr ' ' ',')" 2>/dev/null | grep -c T)
        echo "live_session: processes still stopped: $stopped (should be 0)"
    fi
}
cleanup() {
    trap - EXIT INT TERM HUP
    declare -F record_session >/dev/null && record_session
    rm -rf "$LOCK"
    resume
    report
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

echo "live_session: $(date '+%Y-%m-%d %H:%M:%S %Z'), load average $(sysctl -n vm.loadavg)"
if [ -z "$PIDS" ]; then
    echo "live_session: no trainer ($PATTERN) found; nothing to pause, carrying on."
else
    n=$(echo $PIDS | wc -w | tr -d ' ')
    kill -STOP $PIDS
    echo "live_session: trainer paused ($n processes: $PIDS)"
    # watchdog: resumes the trainer if this script dies without running its trap (kill -9).
    # It acts only when the lock still names this session (the trap removes the lock first),
    # so it can never resume a trainer that a later session has paused.
    ME=$$
    ( trap '' INT HUP TERM
      while kill -0 $ME 2>/dev/null; do sleep 2; done
      if [ "$(cat "$LOCK/pid" 2>/dev/null)" = "$ME" ]; then
          kill -CONT $PIDS 2>/dev/null; rm -rf "$LOCK"
      fi ) >/dev/null 2>&1 &
fi

READERS=$(grep -E '^(ROBUST_TOWERS|OPP_KING_READER) *=' "$ROOT/live_ppo/hud_live.py" | sed 's/ *#.*//' | tr '\n' ' ')
echo "live_session: reader switches (live_ppo/hud_live.py): $READERS"
ARGS="$*"; MARK="$LOCK/start"; touch "$MARK"
record_session() {   # session.json in each run folder this session created
    local d
    for d in $(find "$ROOT/runs/live" -maxdepth 1 -type d -name '20*' -newer "$MARK" 2>/dev/null); do
        printf '{"wrapper": "live_session.sh", "tap_mode": "drag", "trainer_paused": %s, "readers": "%s", "args": "%s", "engine": "%s", "p0088": "%s", "engine_pick": "%s"}\n' \
            "$([ -n "$PIDS" ] && echo true || echo false)" "$READERS" "$ARGS" "$LIVE_ENGINE" "${CR_P0088-}" "$PICK_KIND" > "$d/session.json"
    done
}

echo "live_session: checkpoint $EFF"
echo "live_session: engine $LIVE_ENGINE, CR_P0088=${CR_P0088-(unset)} for $EFF"
echo "live_session:   ($PICK_DESC)"

CR_ENGINE="$LIVE_ENGINE" "$ROOT/.venv/bin/python" "$ROOT/play_live.py" \
    --checkpoint "$CKPT" --seconds 3600 \
    --driver-flags="--loop-timestamps --ability tap --dump-obs --leak-floor 9.5 --elixir-est digit --tap-mode drag --pending-spend" \
    "$@"
rc=$?
echo "live_session: play_live.py exited with $rc"
exit $rc
