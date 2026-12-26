#!/usr/bin/env python3
"""Build a single-page HTML preview of the Documenter sources in docs/src.

Documenter syntax handled: ``inline math``, ```math blocks, !!! admonitions,
relative .md links. Each page becomes a <section>; KaTeX renders the math.

    python3 tools/build_preview.py docs/src docs/make.jl preview/index.html
"""
import base64
import html
import re
import subprocess
import sys
from pathlib import Path

SRC, MAKE, OUT = (Path(a) for a in sys.argv[1:4])


def pages_from_make(text):
    """Return [(group or None, title, path)] in the order of PAGES in make.jl."""
    body = text[text.index("const PAGES"):text.index("makedocs(")]
    out, group = [], None
    for line in body.splitlines():
        s = line.strip()
        m = re.match(r'"([^"]+)"\s*=>\s*\[', s)
        if m:
            group = m.group(1)
            continue
        m = re.match(r'"([^"]+)"\s*=>\s*"([^"]+\.md)"', s)
        if m:
            out.append((group if line.startswith("        ") else None, m.group(1), m.group(2)))
            continue
        if s.startswith("],"):
            group = None
    return out


def page_id(path):
    return "p-" + re.sub(r"[^a-z0-9]+", "-", path.lower().replace(".md", "")).strip("-")


def convert(md, here):
    """Documenter markdown -> pandoc markdown."""
    lines, out, i = md.split("\n"), [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == "```math":
            j = i + 1
            block = []
            while lines[j].strip() != "```":
                block.append(lines[j]); j += 1
            out.append("$$" + "\n".join(block).strip() + "$$")
            i = j + 1
            continue
        if ln.startswith("```"):
            j = i + 1
            out.append(ln)
            while not lines[j].startswith("```"):
                out.append(lines[j]); j += 1
            out.append(lines[j]); i = j + 1
            continue
        m = re.match(r'!!! (\w+)(?: "([^"]*)")?\s*$', ln)
        if m:
            kind, title = m.group(1), m.group(2) or m.group(1).capitalize()
            j, body = i + 1, []
            while j < len(lines) and (lines[j].startswith("    ") or lines[j].strip() == ""):
                if lines[j].strip() == "" and (j + 1 >= len(lines) or not lines[j + 1].startswith("    ")):
                    break
                body.append(lines[j][4:]); j += 1
            out.append(f"::: {{.admonition .{kind}}}")
            out.append(f"**{title}**")
            out.append("")
            out.extend(convert("\n".join(body), here).split("\n"))
            out.append(":::")
            i = j
            continue
        out.append(ln)
        i += 1
    text = "\n".join(out)

    # inline ``math`` outside code spans/blocks
    def inline(segment):
        return re.sub(r"``(.+?)``", lambda m: "$" + m.group(1) + "$", segment)
    parts = re.split(r"(```[\s\S]*?```)", text)
    text = "".join(p if p.startswith("```") else inline(p) for p in parts)

    # local images -> data URIs, so the preview is one self-contained page
    def image(m):
        alt, target = m.group(1), m.group(2)
        if target.startswith(("http", "data:")):
            return m.group(0)
        f = (SRC / Path(here).parent / target).resolve()
        mime = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}.get(f.suffix.lower())
        if not mime or not f.is_file() or SRC.resolve() not in f.parents:
            return m.group(0)
        return f"![{alt}](data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()})"
    text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", image, text)

    # relative links to other pages
    def link(m):
        label, target = m.group(1), m.group(2)
        if target.startswith("http") or ".md" not in target:
            return m.group(0)
        file = target.split("#")[0]
        resolved = (Path(here).parent / file).as_posix()
        parts = []
        for part in resolved.split("/"):
            if part == "..":
                parts.pop()
            elif part not in (".", ""):
                parts.append(part)
        return f"[{label}](#{page_id('/'.join(parts))})"
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)


def pandoc(md):
    r = subprocess.run(
        ["pandoc", "-f", "markdown+tex_math_dollars+fenced_divs+pipe_tables", "-t", "html5", "--mathjax", "--no-highlight"],
        input=md.encode(), capture_output=True, check=True)
    return r.stdout.decode()


pages = pages_from_make(MAKE.read_text())
nav, sections = [], []
current = object()
for group, title, path in pages:
    pid = page_id(path)
    if group != current:
        if group:
            nav.append(f'<p class="grp">{html.escape(group)}</p>')
        current = group
    nav.append(f'<a href="#{pid}" data-p="{pid}">{html.escape(title)}</a>')
    body = pandoc(convert((SRC / path).read_text(), path))
    body = re.sub(r"<h1[^>]*>", "<h1>", body, count=1)
    sections.append(f'<section id="{pid}" data-src="docs/src/{path}">{body}</section>')

template = (Path(__file__).parent / "preview_template.html").read_text()
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(template.replace("{{NAV}}", "\n".join(nav)).replace("{{SECTIONS}}", "\n".join(sections)))
print(f"wrote {OUT} with {len(sections)} pages")
