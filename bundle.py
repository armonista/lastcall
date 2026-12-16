"""Build a self-contained browser version. Requires only Python's standard library."""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"


def bundle(output):
    page = (DOCS/"index.html").read_text(encoding="utf8")
    css = (DOCS/"style.css").read_text(encoding="utf8")
    page = page.replace('<link rel="stylesheet" href="style.css">','<style>'+css+'</style>')
    for name in ("run.js","app.js"):
        code = (DOCS/name).read_text(encoding="utf8")
        page = page.replace(f'<script src="{name}"></script>', '<script>'+code+'</script>')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(page,encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",default=ROOT/"runs"/"Last-Call.html",type=Path)
    bundle(parser.parse_args().out)
