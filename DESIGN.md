# MetisCraft documentation design

The English and Chinese sites use a warm paper ground for daytime reading and
charcoal for dark mode. Keep the three-plane MetisCraft mark, numbered sidebar and header transitions. The website's reading palette is defined in
[site.css](docs/site.css).

| Role | CSS token | Use |
| --- | --- | --- |
| Page and panels | `--metis-paper`, `--metis-panel`, `--metis-surface` | Reading column, navigation and figure surfaces |
| Text | `--metis-ink`, `--metis-muted` | Body, secondary labels and captions |
| Terracotta | `--metis-accent`, `--metis-link` | Emphasis, actionable text and current location |
| Mineral blue and sage | `--metis-blue`, `--metis-sage` | Distinguish technical roles alongside labels and shapes |
| Structure | `--metis-rule`, `--metis-code` | Separators and code surfaces |

Use system serif faces for the page title and section headings, a local sans
serif for body text and monospace for literal fields and commands. Keep CJK
fallbacks in each stack. Pair every reported result with its denominator,
comparison and limitations. Distinguish a prediction's probability from accuracy
over a dataset.

Metis opens in Chinese. The three home links lead directly to SystemOne research,
the MetisCraft software manual and Cookbook experiments. Existing articles keep
their published addresses. Keep implementation research tied to the inspected
versions and link experimental results to the run or reproduction record.

Use the small day and night versions of 小墨 for an occasional tutorial note.
The character reference archive belongs in developer materials.

The English and Chinese home pages share [home.css](docs/assets/home.css) and
the same three section links. Open with the recorded routing decision, followed
by SystemOne, MetisCraft and Cookbook in that order. Keep the same links in the
header on narrow screens. The paired Banking77 results appear below the case.
The manual contains the [command picker](docs/assets/commands.js).
The readout exercise links into the filtered recipe catalog. Keep valid filter
values when switching languages.
For diagrams, give each stage a readable label, keep the mobile reading
order and provide a text equivalent. Update generated workflow and judgment
figures in [the renderer](docs/visuals/src/render.py). The tensor atlas maintains
its own [print and screen palettes](docs/tensor-analysis/src/themes.json).

Check both languages at desktop and phone widths in both themes. Exercise
the palette switch, language links and keyboard figure enlargement in the
[documentation browser checks](scripts/qa_documentation.cjs). Aim for at least
4.5:1 contrast for normal text on the surface where it is displayed.
