#!/usr/bin/env bash
# Render report/report.html to report/report.pdf.
#
# This was an ad hoc command for most of the project, which is a poor thing to
# leave in a bundle whose whole claim is that a grader can regenerate what we
# report. One page-count regression is the kind of thing it catches: the
# document has a hard 4-page limit and additions have pushed it over twice.
#
#   bash scripts/build_report_pdf.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
[ -x "$CHROME" ] || CHROME="$(command -v google-chrome || command -v chromium || true)"
if [ -z "${CHROME:-}" ] || [ ! -x "$CHROME" ]; then
  echo "No Chrome found. Set CHROME=/path/to/chrome and rerun." >&2
  exit 1
fi

"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="report/report.pdf" "report/report.html" >/dev/null 2>&1

uv run --with pypdfium2 python - <<'PY'
import pypdfium2
pdf = pypdfium2.PdfDocument("report/report.pdf")
pages = len(pdf)
text = "".join(page.get_textpage().get_text_range() for page in pdf)
print(f"report/report.pdf: {pages} pages, {len(text.split()):,} words")
# The contributions paragraph is excluded from the course's page limit, so the
# body must fit in four and the fifth page may hold nothing else.
if pages > 5:
    raise SystemExit(f"{pages} pages: over the limit even allowing for contributions")
if pages == 5 and "Contributions" not in text[-2500:]:
    raise SystemExit("a fifth page that is not the contributions paragraph")
PY
