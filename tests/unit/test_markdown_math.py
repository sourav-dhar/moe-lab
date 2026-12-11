"""Local lint for GitHub math rendering: currency dollars escaped, inline math well-formed."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP = ("results/", "papers/", "notebooks/", "docs/research/")


def _md_files():
    out = subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT).decode().split("\n")
    return [f for f in out if f and not f.startswith(SKIP)]


def _prose_lines(text):
    fence = False
    for i, line in enumerate(text.split("\n"), 1):
        if re.match(r"\s*(```|~~~)", line):
            fence = not fence
            continue
        if not fence:
            line = re.sub(r"\$`[^`]+`\$", "", line)  # backtick math form is always safe
            yield i, re.sub(r"`+[^`]*`+", " ", line)


def test_markdown_math_is_unambiguous():
    bad = []
    for f in _md_files():
        for n, line in _prose_lines((ROOT / f).read_text()):
            if re.search(r"(?<!\\)\$(?=\d)", line):
                bad.append(f"{f}:{n}: unescaped currency dollar")
            s = re.sub(r"\\\$", "  ", line)
            for m in re.finditer(r"\$([^$]+)\$", s):
                a, b = m.start(), m.end()
                inner = m.group(1)
                if inner != inner.strip():
                    bad.append(f"{f}:{n}: space inside $...$: {m.group(0)}")
                if (a > 0 and s[a - 1].isalnum()) or (b < len(s) and s[b].isalnum()):
                    bad.append(f"{f}:{n}: alphanumeric next to $...$: {m.group(0)}")
    assert not bad, "\n".join(bad[:30])


def test_site_scripts_show_no_math_delimiters():
    bad = []
    for js in ("learn.js", "glossary.js", "findings.js"):
        p = ROOT / "docs" / js
        if p.exists():
            for n, line in enumerate(p.read_text().split("\n"), 1):
                if re.search(r"(?<![\\$])\$(?!\{)[A-Za-z\\][^$\"]*(?<!\})\$(?!\{)", re.sub(r"\$\{[^}]*\}", "", line)):
                    bad.append(f"docs/{js}:{n}")
    assert not bad, bad[:10]
