#!/usr/bin/env bash
# Run only on an idle Spark approved for a temporary service interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ALLOW_IDLE_SWAP:?Confirm maintenance window with ALLOW_IDLE_SWAP=yes}"
[[ $ALLOW_IDLE_SWAP == yes ]]
: "${HEALTH_URL:?Set HEALTH_URL to your local stock service health endpoint}"
mia=${MIA:-$HOME/recipes/mia-nano}
model=${MODEL:-$HOME/recipes/spark.cu/models/NemoChonk-Nano-95B-A7B-Preview}
py="$mia/.venv/bin/python"
out=${1:-results/run}
unset BF_TEST_MODE BF_DISABLE
[[ -n $out && ! -e $out ]]
mkdir -p "$out"
binary=build/flow-engine
if [[ ${BF_PAIRED:-0} == 1 ]]; then
    binary=build/ab-engine
    export BF_TEST_MODE="$PWD/build/arm-$$"
    [[ ! -e "$BF_TEST_MODE" ]]
    [[ ! -e "$out/A.jsonl" && ! -e "$out/B.jsonl" && ! -e "$out/A2.jsonl" ]]
fi
[[ -x $binary && -x $py ]]
[[ ${TRIALS:-8} =~ ^[1-9][0-9]*$ && ${PANEL_TRIALS:-8} =~ ^[1-9][0-9]*$ ]]
[[ ${SUITE:-original} == original || ${SUITE:-original} == expanded || ${SUITE:-original} == holdout ]]
if [[ ${SUITE:-original} == holdout ]]; then [[ ${BF_PAIRED:-0} == 0 ]]; fi
if [[ ${SUITE:-original} == expanded ]]; then [[ ${BF_PAIRED:-0} == 1 ]]; fi
"$py" -c 'import sys,mistral_common; sys.exit(bool(sys.flags.optimize))'
if ldd "$binary" | grep -F 'not found'; then exit 69; fi
[[ ! -e "$out/experimental.jsonl" && -x build/flow-engine && -s "$mia/nc_pca256.bin" && -e "$model/tekken.json" ]]
exec 9>build/window.lock
flock -n 9
sock="/run/user/$(id -u)/bf-exp-$$.sock"
[[ ! -e "$sock" ]]
pid=
restore() {
    set +e
    trap - EXIT HUP INT TERM
    if [[ -n "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null
        for i in {1..45}; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid"; fi
        wait "$pid" 2>/dev/null
    fi
    rm -f "$sock"
    if [[ -n ${BF_TEST_MODE:-} ]]; then rm -f "$BF_TEST_MODE"; fi
    date -u
    echo "Restoring unmodified mia-nano service"
    systemctl --user start mia-nano || exit 72
    for i in {1..720}; do
        if curl --max-time 3 -fsS "$HEALTH_URL" > "$out/restored.json" 2>/dev/null &&
            "$py" -c 'import json,sys; h=json.load(open(sys.argv[1])); assert h["status"]=="ok" and h["max_seq_len"]==524288 and h["max_slots"]==8 and h["vision"]' "$out/restored.json"; then
            date -u
            echo "Mia restored"
            return 0
        fi
        systemctl --user is-active --quiet mia-nano || exit 73
        sleep 2
    done
    exit 74
}
sha256sum -c results/build.sha256
sha256sum "$binary" build/libbf.so build/kernels.ptx tests/{paired,engine,regular,holdout}.py > "$out/binaries.sha256"
systemctl --user is-active --quiet mia-nano
"$py" tests/engine.py --idle > "$out/before.json"
sleep 2
"$py" tests/engine.py --idle > "$out/idle.json"
"$py" - "$out" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
a,b = [json.loads((root/f"{name}.json").read_text())["health"] for name in ("before","idle")]
for key in ("generation_tokens_total","prompt_tokens_total","prefix_cache_queries"):
    if a[key] != b[key]:
        raise SystemExit("Recent service activity, leaving Mia running")
PY
date -u
trap restore EXIT
trap 'exit 75' HUP INT TERM
systemctl --user stop mia-nano
[[ ! -e "$sock" ]]
echo "Starting isolated engine"
stdbuf -oL -eL "$binary" --model-dir "$model" --gdp-quant mxfp8 --trunk-quant mxfp8 --lm-head-quant mxfp8 --max-seq-len 524288 --slots 8 --mtp 3 --pca-sidecar "$mia/nc_pca256.bin" --serve-socket "$sock" > "$out/engine.log" 2>&1 &
pid=$!
for i in {1..720}; do
    kill -0 "$pid"
    if [[ -S "$sock" ]]; then break; fi
    sleep 2
done
[[ -S "$sock" ]]
date -u
echo "Running isolated engine trials"
if [[ ${BF_PAIRED:-0} == 1 ]]; then
    timeout 20m "$py" -u tests/paired.py --socket "$sock" --trials "${TRIALS:-8}" --dest "$out" --suite "${SUITE:-original}" > "$out/sequence.jsonl"
elif [[ ${SUITE:-original} == holdout ]]; then
    timeout 20m "$py" -u tests/holdout.py --socket "$sock" --trials "${TRIALS:-5}" --checks "$out/answers.jsonl" > "$out/experimental.jsonl"
    timeout 20m "$py" -u tests/regular.py --socket "$sock" --trials "${PANEL_TRIALS:-8}" > "$out/panel.jsonl"
else
    timeout 20m "$py" -u tests/engine.py --socket "$sock" --trials "${TRIALS:-5}" > "$out/experimental.jsonl"
fi
grep -q 'Blood first dispatch slot=1 ' "$out/engine.log"
grep -q 'Blood first dispatch slot=7 ' "$out/engine.log"
if [[ ${SUITE:-original} == expanded || ${SUITE:-original} == holdout ]]; then
    grep -q 'Blood first dispatch slot=14 ' "$out/engine.log"
    grep -q 'Blood expert sequence slots=12,13,15,16 ' "$out/engine.log"
fi
echo "Trials finished"
restore
