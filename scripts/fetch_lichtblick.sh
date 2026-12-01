#!/usr/bin/env bash
# Fetch the pinned Lichtblick web build for the Foxglove backdoor (NOT run by any agent: a download needs Zach's yes).
#   Lichtblick v1.31.0 (2026-11-16), github.com/lichtblick-suite/lichtblick, MPL-2.0
#   lichtblick-web.tar.gz, 40752745 bytes, sha256 53e82b04c887cba89e6cb382128943929c13eedce5e80578f4a11c98cb5610df
# The fetch checks size and sha256 (a mismatch installs nothing), refuses archive members outside the build, and records
# SOURCE.json beside it in ~/.local/share/robot-dashboard/lichtblick-1.31.0. Then `robot-dashboard serve` serves it.
set -euo pipefail
exec /home/bam/robot_dashboards/.venv/bin/robot-dashboard lichtblick fetch "$@"
