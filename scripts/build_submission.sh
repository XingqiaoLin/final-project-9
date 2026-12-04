#!/usr/bin/env bash
# Build the submission zip: team9-final-project.zip, plus the PDF beside it.
#
#   REPORT_PDF=/path/to/submitted-report.pdf bash scripts/build_submission.sh [destination]
#
# REPORT_PDF is the PDF you are submitting (exported from the final document).
# It is required: report/report.pdf in the repository is an earlier draft, and
# shipping that one beside a different submitted PDF is how a grader ends up
# reading two contradictory documents.
#
# Default destination is ~/Downloads/06763-final-submission.
#
# This was an ad hoc zip command for most of the project. A bundle whose whole
# claim is "a grader can regenerate our numbers" should not itself be built by
# a command nobody can see, and more practically: the zip has to carry
# data/raw and data/clean, which .gitignore excludes, so building it from git
# alone silently ships something that cannot run. The list below is therefore
# explicit, and the script fails rather than produce a bundle missing a part.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${REPORT_PDF:-}" ] || [ ! -f "$REPORT_PDF" ]; then
  echo "Set REPORT_PDF to the final PDF you are submitting, e.g." >&2
  echo "  REPORT_PDF=~/Downloads/report.pdf bash scripts/build_submission.sh" >&2
  exit 1
fi
if ! head -c 5 "$REPORT_PDF" | grep -q '^%PDF'; then
  echo "$REPORT_PDF is not a PDF" >&2
  exit 1
fi

DEST="${1:-$HOME/Downloads/06763-final-submission}"
NAME="team9-final-project"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Tracked files first, at the committed state, so the bundle cannot pick up an
# uncommitted edit that nobody can get back to.
if [ -n "$(git status --porcelain)" ]; then
  echo "The working tree is dirty. Commit first: the zip is built from HEAD," >&2
  echo "so anything uncommitted would be missing from it." >&2
  exit 1
fi
mkdir -p "$STAGE/$NAME"
git archive HEAD | tar -x -C "$STAGE/$NAME"

# The submitted PDF replaces the earlier draft at report/report.pdf, so the zip
# and the upload carry the same document.
cp "$REPORT_PDF" "$STAGE/$NAME/report/report.pdf"

# Then the parts .gitignore keeps out of the repository but a grader needs.
for part in data/raw data/clean; do
  if [ ! -d "$part" ]; then
    echo "$part is missing; run bash reproduce.sh first" >&2
    exit 1
  fi
  mkdir -p "$STAGE/$NAME/$(dirname "$part")"
  cp -R "$part" "$STAGE/$NAME/$part"
done

# No secrets, which the rubric asks about explicitly.
if find "$STAGE/$NAME" \( -name '.env' -o -name '*.pem' -o -name 'id_rsa*' \
      -o -name '*credentials*' -o -name '*.key' \) -print | grep -q .; then
  echo "Refusing to build: something that looks like a secret is staged." >&2
  exit 1
fi

mkdir -p "$DEST"
rm -f "$DEST/$NAME.zip"
(cd "$STAGE" && zip -qr "$DEST/$NAME.zip" "$NAME" -x '*/__pycache__/*' '*.pyc')
cp "$REPORT_PDF" "$DEST/team9-report.pdf"

SIZE_MB=$(( $(wc -c < "$DEST/$NAME.zip") / 1000000 ))
echo "$DEST/$NAME.zip  ${SIZE_MB} MB of the course's 500 MB limit"
echo "$DEST/team9-report.pdf"
if [ "$SIZE_MB" -gt 500 ]; then
  echo "Over the limit." >&2
  exit 1
fi
echo
echo "Check it the way a grader would, in an empty directory and not here:"
echo "  d=\$(mktemp -d) && unzip -q $DEST/$NAME.zip -d \$d && cd \$d/$NAME"
echo "  rm -rf .venv data/clean report/numbers.json report/figures results/*.json"
echo "  uv sync --frozen && bash reproduce.sh"
