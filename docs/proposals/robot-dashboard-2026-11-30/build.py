"""Build reports/robot-dashboard-proposals-2026-11-30.html from head + body parts (static proposal page)."""
from pathlib import Path
here = Path(__file__).parent
out = Path("/home/bam/robot_dashboards/reports/robot-dashboard-proposals-2026-11-30.html")
out.write_text("".join((here / p).read_text() for p in ("head.html", "body1.html", "body2.html")))
print(out)
