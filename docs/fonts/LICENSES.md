# Font licences

All fonts are self-hosted as latin-subset woff2 files (no external font CDN). Every one is under the SIL Open Font License 1.1 (https://openfontlicense.org), which permits redistribution and embedding.

| File | Family | Use | Copyright |
|---|---|---|---|
| `newsreader-latin-wght-normal.woff2`, `newsreader-latin-wght-italic.woff2` | Newsreader (variable, weight 200-800) | headlines, prose, pull-quotes | Copyright 2020 The Newsreader Project Authors (https://github.com/productiontype/Newsreader) |
| `ibm-plex-sans-latin-{400,500,600}-normal.woff2` | IBM Plex Sans | data, tables, captions, UI (tabular numerals via `font-variant-numeric`) | Copyright 2019 IBM Corp. (https://github.com/IBM/plex) |
| `ibm-plex-mono-latin-400-normal.woff2` | IBM Plex Mono | code and measurements | Copyright 2019 IBM Corp. (https://github.com/IBM/plex) |

Source of the subsets: the Fontsource packages (`@fontsource-variable/newsreader`, `@fontsource/ibm-plex-sans`, `@fontsource/ibm-plex-mono`), which redistribute the upstream OFL fonts unmodified apart from subsetting and woff2 compression.
