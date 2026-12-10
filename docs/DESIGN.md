# Design system: the editorial layer

The companion page and the README read like a magazine feature on mixture-of-experts research: warm paper, deep ink, one accent used sparingly, a muted teal for data, serif headlines, tabular figures for numbers. This file records the system so changes stay inside it. Mode: **Read** (the visitor is here to understand), with the interactive charts as plates in the article.

Implementation: `docs/editorial.css` (tokens and components, loaded after the structural `<style>` in `index.html`), `docs/editorial.js` (behaviour), `docs/fonts/` (self-hosted, see `LICENSES.md`), `tools/make_explainers.py` (animated SVG explainers), `tools/make_readme_art.py` (README masthead, strip, divider).

## Type

| Role | Face | Scale |
|---|---|---|
| Display, headlines, prose, pull-quotes | Newsreader (variable, 200-800; roman + italic) | h1 clamp(3.2rem, 8.4vw, 6rem) / .92, -0.03em; h2 clamp(2.1rem, 4.6vw, 3.3rem) / 1.04; plate titles 1.22rem; prose 1.14rem / 1.62; deck italic 1.2-1.55rem; pull-quote italic 1.5-2.2rem |
| Data, tables, captions, UI | IBM Plex Sans 400/500/600, `tabular-nums lining-nums` on every figure | body 16px; table 0.84rem; small-caps labels 0.64-0.72rem, +0.12em tracking |
| Code, measurements | IBM Plex Mono 400 | 0.84em |

Measure: prose 68ch, display max 6rem, tracking never below -0.04em. Headings are balanced. The lead paragraph carries a drop cap; chapters carry a large italic numeral in the left gutter.

## Colour tokens

| Token | Light | Dark | Use |
|---|---|---|---|
| `--paper` / `--bg` | #f5f0e6 | #151310 | page |
| `--panel` | #faf6ee | #1c1a16 | stage, callouts |
| `--ink` | #1c1a16 | #ece6d8 | text, rules |
| `--ink-2` | #4a453a | #c5bdab | secondary text |
| `--muted` | #6a6354 | #a39b86 | labels, captions |
| `--rule`, `--rule-2`, `--grid` | #d6cdba, #ebe4d3, #e4dcc8 | #38342b, #25221c, #2c2922 | hairlines, grids |
| `--accent` | #a8321f | #e8836b | the one accent: drop cap, quote marks, active chapter, progress hairline, "loses" |
| `--data` | #2d5f66 | #86b5b5 | muted second hue: explainers, "wins" shapes use `--good` |
| `--good` | #2d6a4f | #7fc4a0 | verdict "wins" |

The dark theme is designed, not inverted: the paper becomes a warm near-black, ink a warm off-white, the accent is lightened and warmed for contrast on dark. Every text pair is AA in both themes (Lighthouse accessibility 100). Chart series colours stay fixed per entity (a conversion keeps its hue everywhere); they are the one place the page is not monochrome.

## Spacing and layout

Scale 4 / 8 / 16 / 24 / 40 / 72 / 112 px (`--s1`..`--s7`). Chapter padding 112 above, 72 below; more space above a heading than below. Wrap 1120px; at 1080px and up a chapter head is a 3-column grid (numeral | title and lede | marginalia). Figures may break out to 1320px (`.bleed`). Radius 2px; no shadows; no cards: plates are a hairline ink rule above the figure.

## Motion

One authored moment per surface, never decorative: staged reveal on scroll (opacity and 18px translate, once, exponential ease-out, staggered by sibling index); count-up for headline numbers (the final value is in the DOM text); reading progress as a 2px hairline; scroll-spy underline on the running header; training clips and SVG explainers play only while on screen and have a pause control (videos). `prefers-reduced-motion: reduce` turns off reveal, count-up, smooth scroll, video autoplay and all CSS animation. Nothing autoplays with sound.

## Components

Masthead (double rule, issue and date) · deck · drop cap · running header with chapter links, scroll-spy and theme toggle · skip link · chapter head with gutter numeral · pull-quote (real findings) · marginal note (`.note`: caveats such as H200 against H100, the FP8 checkpoint, seed noise) · plate (`.panel`: auto-numbered "Fig. n", italic caption, hairline top rule) · headline-stat strip (`.stats`) · hairline table with small-caps verdict chips that carry a shape cue (triangle up = wins, triangle down = loses, diamond = inconclusive) · video figure with poster, play/pause button and credit line (`figure.vid`) · SVG explainer figure (`.xpf`) · footer rule.

## README

GitHub-flavoured Markdown cannot carry CSS, so the README borrows the same system through SVG: masthead, headline strip and chapter divider, each with a light and a dark variant selected by `<picture>`, set in a system serif stack (no web fonts). Captions are italic `<sub>`; secondary material sits in `<details>`; caveats in `> [!NOTE]` and `> [!IMPORTANT]` callouts.

## Checks

Lighthouse (mobile and desktop) for performance, accessibility and best practices; screenshots at 390, 820 and 1440px in both themes (`docs/design/`); `tests/unit/test_editorial_site.py`; the existing `tools/check_site.py`, `check_numbers.py` and `check_no_removal.py`.

The page was checked at 390, 820 and 1440px in both themes; the screenshots are kept in `docs/design/`.

## Revision notes (review follow-up)

- Running header: the brand and the theme toggle are fixed at every width; only the chapter links scroll (edge-faded, scrollbar hidden). The GitHub link is shown from 700px up and is always in the footer.
- Data files load deferred; if one fails or takes over 45 seconds, a `role="status"` notice with a "Try again" button is shown (`#data-status`).
- Hardware wording is derived from the `gpu` field of `results/full/run_*.json`: 95 runs on an H100 80GB, 7 on an H200.
- One pull-quote per part; secondary quotes are marginal notes (`.obs`); the pruning one is labelled "an observation, not a finding".
- The eight conversions are one plate (a ruled list under a Fig. label), not boxed cards. Headline numbers: the four-cell strip leads; the second row is a quiet ledger.
- Chart labels are raised in viewBox units on narrow screens (`--fs`, set in `editorial.js`) so they stay near 11px on screen.

## Glossary (chapter 09)

A reference chapter after Part II: the editorial head, then a filter box and theme buttons, the metrics cheat-sheet as a hairline table, a collapsed index by README section, and one article per term (term and theme in the left column, the one- or two-sentence definition and a closed `<details>` with the other seven parts on the right; stacked on narrow screens). `docs/GLOSSARY.md` is the source of truth; `tools/make_glossary.py` builds `docs/glossary.js` from it and `docs/glossary-page.js` draws the list. The filter is a live-region status (`role="status"`), the tables scroll sideways inside a focusable region with a sticky first column, links between terms open the target entry, and with `prefers-reduced-motion` the jump and the highlight fade are instant. Checks: `tests/unit/test_glossary.py` and `tools/check_site.py` (freshness of `glossary.js`).

