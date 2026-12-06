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
# A model of the form MODE:ARGUMENT passes an argument to the mode, which the
# tests use for a file to write process ids to, or a size:
#
#   slow-tree:PIDFILE    starts a grandchild that shares the pipes, writes its
#                        own and the grandchild's pid to PIDFILE, prints the
#                        init message, then waits (it never answers)
#   result-tree:PIDFILE  the same, but answers with a result at once and then
#                        keeps waiting, like a wrapper whose descendants outlive
#                        the answer
#   eof-hang:PIDFILE     closes its stdout (so the reader sees end of output)
#                        and then sleeps without exiting
#   leaky-exit:PIDFILE   starts a grandchild that keeps the pipes open, prints
#                        the init message and exits without a result
#   chatty:BYTES         writes BYTES of diagnostics to stderr with shell
#                        builtins (so a closed stderr pipe kills it), then
#                        answers
#   huge-line            prints one 33 MiB line, then answers
#   huge-total           prints 70 lines of 1 MiB, then answers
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

# A grandchild that shares the pipes; its pid and ours go to the file in $1.
spawn_grandchild() {
    sleep 30 &
    printf '%s\n%s\n' "$$" "$!" >"$1"
}

# $1 MiB of 'a' (without a newline) on stdout.
megabytes() {
    head -c "$(($1 * 1048576))" /dev/zero | tr '\0' a
}

mode="${model%%:*}"
argument="${model#*:}"
case "$mode" in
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
    slow-tree)
        spawn_grandchild "$argument"
        printf '%s\n' "$init"
        wait
        ;;
    result-tree)
        spawn_grandchild "$argument"
        printf '%s\n' "$init" "$assistant" "$result"
        wait
        ;;
    eof-hang)
        printf '%s\n' "$$" >"$argument"
        printf '%s\n' "$init"
        exec >&-
        exec sleep 30
        ;;
    leaky-exit)
        spawn_grandchild "$argument"
        printf '%s\n' "$init"
        exit 0
        ;;
    chatty)
        printf '%s\n' "$init"
        for ((i = 0; i < argument / 100; i++)); do
            printf '%99s\n' x >&2
        done
        printf '%s\n' "$assistant" "$result"
        ;;
    huge-line)
        megabytes 33
        printf '\n%s\n' "$result"
        ;;
    huge-total)
        megabytes 70 | fold -w 1048575
        printf '\n%s\n' "$result"
        ;;
    *)
        die "unknown model $model"
        ;;
esac
