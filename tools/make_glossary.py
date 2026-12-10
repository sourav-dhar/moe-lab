"""Build docs/glossary.js (the data behind the companion page's Glossary section) from docs/GLOSSARY.md.

    python tools/make_glossary.py            write docs/glossary.js
    python tools/make_glossary.py --check    exit 1 if docs/glossary.js is not what the Markdown builds

docs/GLOSSARY.md is the source of truth. Its shape is fixed (tests/unit/test_glossary.py checks it):

    ## Metrics cheat-sheet          a table: [label](#term-anchor) | meaning | better | where reported
    ## Index by where it is used    a table: README heading | [term](#term-anchor), ...
    ## 1. Group title               one group heading per theme (the number is the order)
    ### Term                        one entry, with these paragraphs in this order:
        **In plain English.** ... **How it is calculated.** ... **Worked example.** ... **What it tells you.** ...
        **Where we use it.** ... **Pitfalls.** ... **Code.** ... **Further reading.** ...

The page script (docs/glossary-page.js) renders the inline Markdown (`code`, [links](#anchor), *italic*) itself, so the
text is stored as written.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'docs' / 'GLOSSARY.md'
OUT = ROOT / 'docs' / 'glossary.js'
FIELDS = ['In plain English', 'How it is calculated', 'Worked example', 'What it tells you', 'Where we use it', 'Pitfalls', 'Code',
          'Further reading']


def slug(heading):
    """GitHub's heading anchor: lower-case, drop punctuation other than hyphens, spaces to hyphens."""
    return re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')


def _cells(row):
    return [c.strip() for c in row.strip().strip('|').split('|')]


def _table(lines):
    rows = [l for l in lines if l.startswith('|')]
    return [_cells(r) for r in rows[2:]]          # drop the header and the separator


def _link(cell):
    m = re.fullmatch(r'\[(.+?)\]\(#([\w-]+)\)', cell)
    if not m:
        raise ValueError(f'expected a [label](#anchor) cell, got {cell!r}')
    return m.group(1), m.group(2)


def parse(md):
    parts = re.split(r'^(?=#{2,3} )', md, flags=re.M)
    data = {'fields': FIELDS, 'groups': [], 'entries': [], 'cheat': [], 'index': []}
    group = None
    for part in parts:
        head, _, rest = part.partition('\n')
        if head.startswith('### '):
            if group is None:
                raise ValueError(f'entry {head!r} before any group')
            term = head[4:].strip()
            paras = [p.strip() for p in re.split(r'\n\s*\n', rest.strip()) if p.strip()]
            vals = {}
            for p in paras:
                m = re.match(r'\*\*(.+?)\.\*\* (.+)', p, re.S)
                if not m:
                    raise ValueError(f'{term}: paragraph without a bold field name: {p[:50]!r}')
                vals[m.group(1)] = ' '.join(m.group(2).split())
            if list(vals) != FIELDS:
                raise ValueError(f'{term}: fields are {list(vals)}, expected {FIELDS}')
            data['entries'].append({'id': slug(term), 'term': term, 'group': group, 'f': [vals[k] for k in FIELDS]})
        elif head.startswith('## '):
            title = head[3:].strip()
            m = re.match(r'(\d+)\. (.+)', title)
            if m:
                group = f'g{m.group(1)}'
                data['groups'].append({'id': group, 'title': m.group(2)})
            elif title == 'Metrics cheat-sheet':
                for label, meaning, better, where in _table(rest.split('\n')):
                    lab, anchor = _link(label)
                    data['cheat'].append({'label': lab, 'anchor': anchor, 'meaning': meaning, 'better': better, 'where': where})
            elif title == 'Index by where it is used':
                for section, terms in _table(rest.split('\n')):
                    links = [_link(t.strip()) for t in re.split(r'(?<=\)), ', terms)]
                    data['index'].append({'section': section, 'terms': [{'label': a, 'anchor': b} for a, b in links]})
    return data


def render(data):
    return 'window.MOELAB_GLOSSARY = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n'


def build():
    return render(parse(SRC.read_text(encoding='utf-8')))


def main(argv):
    text = build()
    if '--check' in argv:
        ok = OUT.exists() and OUT.read_text(encoding='utf-8') == text
        print('glossary.js ok' if ok else 'docs/glossary.js is stale: run `python tools/make_glossary.py`')
        return 0 if ok else 1
    OUT.write_text(text, encoding='utf-8')
    print(f'wrote {OUT.relative_to(ROOT)} ({len(text) // 1024} KiB)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
