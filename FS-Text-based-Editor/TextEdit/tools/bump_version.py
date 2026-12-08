"""Set the version number everywhere it's written: python tools/bump_version.py 2.30.1

"FS204 2nd Edition ver." is fixed; only the number after it changes. The instructions show the
number the panel is running (web/help_*.html carry a __VERSION__ placeholder)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(v):
    if not re.fullmatch(r"\d+\.\d+\.\d+", v):
        sys.exit("Give a version like 2.30.1")
    (ROOT / "VERSION").write_text(v + "\n")
    pkg = ROOT / "package.json"
    d = json.loads(pkg.read_text(encoding="utf-8"))
    d["version"] = v
    pkg.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for path, pat, rep in (
            ("manifest.xml", r"<Version>[\d.]+</Version>", f"<Version>{v}</Version>"),
            ("web/index.html", r'const UI_BUILD = "[\d.]+";', f'const UI_BUILD = "{v}";'),
            ("README.md", r"\*\*FS204 2nd Edition ver\.[\d.]+\*\*", f"**FS204 2nd Edition ver.{v}**")):
        p = ROOT / path
        s = p.read_text(encoding="utf-8")
        s2, k = re.subn(pat, rep, s, count=1)
        if not k:
            sys.exit(f"Couldn't find the version in {path}")
        p.write_text(s2, encoding="utf-8")
    print("version", v)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
