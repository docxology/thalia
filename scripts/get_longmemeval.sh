#!/usr/bin/env bash
# Download the LongMemEval_S benchmark (external, ~277 MB, not committed).
# Source: huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (Wu et al., 2025).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/data/longmemeval"
mkdir -p "$DIR"
COMMIT_SHA="98d7416c24c778c2fee6e6f3006e7a073259d48f"
EXPECTED_BYTES="277383467"
EXPECTED_SHA256="d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
URL="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
TARGET="$DIR/longmemeval_s.json"
PARTIAL="$DIR/longmemeval_s.${COMMIT_SHA:0:12}.json.partial"

validate_file() {
  local candidate="$1"
  uv run --project "$ROOT" python - "$candidate" "$ROOT" "$EXPECTED_BYTES" "$EXPECTED_SHA256" <<'PY'
import hashlib
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
PROJECT_ROOT = pathlib.Path(sys.argv[2])
expected_bytes = int(sys.argv[3])
expected_sha256 = sys.argv[4]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT.parent.parent):
    text = str(_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from src.evaluation.longmemeval import validate_longmemeval_payload

size = path.stat().st_size
if size != expected_bytes:
    raise SystemExit(
        f"LongMemEval download has unexpected byte size: got {size}, expected {expected_bytes}"
    )
with path.open("rb") as fh:
    digest = hashlib.file_digest(fh, "sha256").hexdigest()
if digest != expected_sha256:
    raise SystemExit(
        f"LongMemEval download SHA-256 mismatch: got {digest}, expected {expected_sha256}"
    )
try:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    validate_longmemeval_payload(payload)
except Exception as exc:
    raise SystemExit(f"LongMemEval download is partial or invalid: {type(exc).__name__}: {exc}")
print(f"validated records={len(payload)} bytes={size} sha256={digest}")
PY
}

if [[ -f "$TARGET" ]] && validate_file "$TARGET"; then
  echo "Already present and validated: $TARGET ($(du -h "$TARGET" | cut -f1))"
  exit 0
fi

echo "Downloading LongMemEval_S (${COMMIT_SHA}) to $TARGET ..."
# Continue an interrupted transfer, retry transient failures, and keep a
# partial file separate from the validated target so consumers never ingest a
# truncated or unverified JSON document.
curl --fail --show-error --location --retry 5 --retry-delay 2 --retry-connrefused \
  --continue-at - "$URL" -o "$PARTIAL"
if ! validate_file "$PARTIAL"; then
  rm -f "$PARTIAL"
  echo "Removed invalid partial download ($PARTIAL) so the next invocation starts clean." >&2
  exit 1
fi
mv "$PARTIAL" "$TARGET"
echo "Done: $(du -h "$TARGET" | cut -f1)"
