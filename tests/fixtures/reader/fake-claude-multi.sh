#!/bin/bash
# Stand-in for the `claude` CLI for the multi-image request (the dispute
# tiebreaker), used by tests/reader_claude.rs.
#
# It checks the exact argument vector (the stripped-down setup with the
# tiebreaker's own system prompt) and the shape of the one stdin line: one user
# message whose content is the three test images, as `image` blocks in order,
# and then one `text` block with the prompt, last. It refuses (stderr message,
# exit 3) on any mismatch, so a changed request shape fails the test. The model
# argument chooses what it does:
#
#   ok      canned stream-json ending in a successful result
#   error   a result with is_error true
#   slow    sleeps far longer than any test timeout (exec, so a kill reaches it)
#
# The test images are FF D8 61 62 63 (a JPEG-looking blob, base64 /9hhYmM=), a
# PNG signature followed by xyz (base64 iVBORw0KGgp4eXo=) and FF D8 64 65 66
# (base64 /9hkZWY=).

die() {
    echo "fake-claude-multi: $*" >&2
    exit 3
}

model="$3"
expected=(
    -p --model "$model" --effort low --tools "" --strict-mcp-config
    --setting-sources "" --disable-slash-commands --no-session-persistence
    --system-prompt "You settle disputed words in scanned text by looking at the images."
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
    '"type":"base64"' \
    '"media_type":"image/jpeg"' \
    '"media_type":"image/png"' \
    '"text":"Settle dispute 1."'; do
    case "$line" in
        *"$part"*) ;;
        *) die "stdin line lacks $part: ${line:0:300}" ;;
    esac
done
# The three images in order, then the text block, last.
case "$line" in
    *'"data":"/9hhYmM="'*'"data":"iVBORw0KGgp4eXo="'*'"data":"/9hkZWY="'*'"type":"text"'*) ;;
    *) die "the blocks are not three images then the text: ${line:0:300}" ;;
esac
# Exactly three image blocks and one text block.
images="${line//\"type\":\"image\"/#}"
images="${images//[^#]/}"
[ "${#images}" -eq 3 ] || die "expected 3 image blocks, found ${#images}"
texts="${line//\"type\":\"text\"/#}"
texts="${texts//[^#]/}"
[ "${#texts}" -eq 1 ] || die "expected 1 text block, found ${#texts}"
# One line only.
if IFS= read -r more; then die "more than one stdin line"; fi

init='{"type":"system","subtype":"init","session_id":"s1"}'
result='{"type":"result","subtype":"success","is_error":false,"result":"{\"1\": \"B\"}","session_id":"s1"}'

case "$model" in
    ok)
        printf '%s\n' "$init" "$result"
        ;;
    error)
        printf '%s\n' "$init" '{"type":"result","subtype":"error_during_execution","is_error":true,"result":"model overloaded","session_id":"s1"}'
        ;;
    slow)
        printf '%s\n' "$init"
        exec sleep 30
        ;;
    *)
        die "unknown model $model"
        ;;
esac
