#!/bin/bash
# Stand-in for the `claude` CLI, used by tests/reader_claude.rs through
# `SCAND_CLAUDE_BIN`-style configuration (the test passes this path as the
# program).
#
# It checks the exact argument vector and the shape of the one stdin line the
# reader sends, and refuses (stderr message, exit 3) on any mismatch, so a
# changed command line fails the test. The model argument chooses what it does:
#
#   ok      canned stream-json ending in a successful result
#   noisy   the same after blank lines, a non-JSON line and other messages
#   error   a result with is_error true
#   nores   exits cleanly without ever sending a result
#   slow    sleeps far longer than any test timeout (exec, so a kill reaches it)
#
# The test image is the five bytes FF D8 61 62 63, whose base64 is /9hhYmM=.

die() {
    echo "fake-claude: $*" >&2
    exit 3
}

model="$3"
expected=(
    -p --model "$model" --effort low --tools "" --strict-mcp-config
    --setting-sources "" --disable-slash-commands --no-session-persistence
    --system-prompt "You transcribe scanned text exactly."
    --input-format stream-json --output-format stream-json --verbose
)
actual=("$@")
[ "$#" -eq "${#expected[@]}" ] || die "expected ${#expected[@]} arguments, got $#: $*"
for ((i = 0; i < ${#expected[@]}; i++)); do
    [ "${actual[$i]}" = "${expected[$i]}" ] || die "argument $((i + 1)) is '${actual[$i]}', expected '${expected[$i]}'"
done

IFS= read -r line || die "no stdin line"
for part in \
    '"type":"user"' \
    '"role":"user"' \
    '"type":"image"' \
    '"type":"base64"' \
    '"media_type":"image/jpeg"' \
    '"data":"/9hhYmM="' \
    '"type":"text"' \
    '"text":"Transcribe'; do
    case "$line" in
        *"$part"*) ;;
        *) die "stdin line lacks $part: ${line:0:300}" ;;
    esac
done

init='{"type":"system","subtype":"init","session_id":"s1"}'
assistant='{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Complete Template B-1\nsecond line"}]}}'
result='{"type":"result","subtype":"success","is_error":false,"result":"Complete Template B-1\nsecond line","session_id":"s1"}'

case "$model" in
    ok)
        printf '%s\n' "$init" "$assistant" "$result"
        ;;
    noisy)
        printf '\n%s\n%s\n%s\n%s\n' "$init" "this is not json" "$assistant" "$result"
        ;;
    error)
        printf '%s\n' "$init" '{"type":"result","subtype":"error_during_execution","is_error":true,"result":"model overloaded","session_id":"s1"}'
        ;;
    nores)
        printf '%s\n' "$init" "$assistant"
        ;;
    slow)
        printf '%s\n' "$init"
        exec sleep 30
        ;;
    *)
        die "unknown model $model"
        ;;
esac
