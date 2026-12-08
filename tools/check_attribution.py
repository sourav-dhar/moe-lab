"""Reject AI-attribution in commit messages and PR descriptions.

    python tools/check_attribution.py FILE...        (FILE '-' = stdin; used by the commit-msg hook and by CI)
    git log --format=%B origin/main..HEAD | python tools/check_attribution.py -
"""
import re
import sys

PATTERNS = [r'co-authored-by', r'generated (with|by)', r'\bclaude\b', r'\banthropic\b', r'\bchatgpt\b', r'\bcopilot\b',
            r'\bcodex\b', r'\bgemini\b', r'\bopenai\b', r'noreply@', r'🤖', r'\bAI[- ](generated|assisted|written)\b',
            r'\bas an AI\b', r'\bLLM[- ]generated\b']
RX = re.compile('|'.join(f'(?:{p})' for p in PATTERNS), re.I)


def offending(text):
    """Lines of `text` that carry an attribution; comment lines (git's '#') are ignored."""
    return [l for l in text.splitlines() if not l.lstrip().startswith('#') and RX.search(l)]


if __name__ == '__main__':
    bad = []
    for f in sys.argv[1:] or ['-']:
        text = sys.stdin.read() if f == '-' else open(f, encoding='utf-8').read()
        bad += offending(text)
    for l in bad:
        print(f'attribution not allowed: {l.strip()}')
    sys.exit(1 if bad else 0)
