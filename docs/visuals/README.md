# MetisCraft visual assets

The primary identity combines the MetisCraft wordmark with three slanted vertical planes, preserving the original project-showcase silhouette. Teal `#087f78`, graphite `#243438` and a
small amount of warm gold `#bd8c36` connect the repository and documentation.

| Asset | Use |
|---|---|
| [Sunlit Pages guide](figures/metis-guide-chibi.png) · [Starlit Reverie guide](figures/metis-guide-night.png) | Cookbook entrance, tutorial reading tips and optional installation note |
| [Adaptive three-plane mark](figures/mark.svg) | Documentation header, small icons and favicon |
| [Light wordmark](figures/wordmark-light.svg) · [dark wordmark](figures/wordmark-dark.svg) | README title and compact brand lockup |
| [Light banner](figures/hero-light.svg) · [dark banner](figures/hero-dark.svg) | Optional wide banner |
| [Social preview](figures/social-preview.png) | Repository sharing image, 1200 × 630 |
| [Workflow](figures/pipeline.svg) · [mobile workflow](figures/pipeline-mobile.svg) | Data → train → calibrate → evaluate → serve |
| [Mobile judgments](figures/judgments-mobile.svg) | Four illustrative examples in a readable vertical layout |
| [Judgment examples](figures/judgments.svg) | Constructed examples, explicitly not benchmark results |

The diagrams and marks have editable SVG sources. Rebuild them with
`python docs/visuals/src/render.py`; the script uses only Python's standard library.
PNG banner and social exports are rendered from those SVG files at their declared
canvas sizes; the favicon is a 64 × 64 export of the three-plane mark. Use an SVG renderer
(such as a browser or `rsvg-convert`) to refresh the PNGs after changing the SVGs.
The reading guide is a pair of transparent raster illustrations. The homepage and
repository header use the project's typographic identity.

## Character direction

Metis (小墨) follows the A / Parchment Librarian design in the v1.1 character handoff.
She has long, wavy tea-brown hair and amber-gold eyes. In the day illustration,
**晴窗书影 / Sunlit Pages**, she wears a beret with a flower and feather and reads
an open star atlas. In **墨夜星辉 / Starlit Reverie** she looks up from the atlas,
wearing a dark dress with crescent and star embroidery. Each is a full seated
chibi figure with transparent margins on all sides.

These two illustrations are local candidates for review. Public release and reuse
terms for the artwork are pending the project owner's review. The
[day generation record](metis-guide-chibi-prompt.txt) and
[night generation record](metis-guide-night-prompt.txt) give the reference inputs,
production prompts and file hashes. The [original portrait](figures/avatar.png),
[former guide](figures/metis-guide.png) and [early gown](figures/metis-night-gown.png)
document earlier designs. Their dated prompts are preserved with the project.

## Reading guide placement

Use the three-plane mark at favicon sizes. Both guide images use the same 160 × 160
square at the Cookbook entrance, with contain sizing and no cropping or scaling.
On narrow screens the card stacks vertically to retain that size. Each of the three
core tutorials includes one reading tip at a useful transition: compare the recorded
response with a baseline, inspect the CPU run's files, or align task names before training.
These tips use the same images at 120 × 120, reduced together to 100 × 100 on small screens.

The installation page also has a collapsed version-check note with the 120 px reading guide.

The page theme selects Sunlit Pages in light mode and Starlit Reverie in dark mode. There is no separate outfit control or stored outfit preference.
Containers provide `data-metis-light-src`, `data-metis-dark-src` and their localized
`-alt` values; `data-metis-theme` records the selected theme. Images and their ordinary
new-tab links use `data-metis-portrait` and `data-metis-full`.

Keep the image background transparent and borderless, with its surrounding surface
following the page theme. The guide stays in the document flow, never floats over
reading content and adds no animation. The workflow has a vertical variant for narrow
screens; diagrams should not be shrunk until their labels are unreadable.

## Theme variants

The [light mark](figures/mark-light.svg) is teal, the [dark mark](figures/mark-dark.svg) is silver-gray, and a [graphite monochrome export](figures/mark-ink.svg) supports neutral contexts. The site header and favicon follow the selected theme; the adaptive SVG also follows the system color scheme when opened independently. The GitHub wordmark uses its light/dark picture sources. These are project assets, not account-avatar changes.

## Web delivery

The 1,254 px PNG illustrations remain the editable/generation references and the
full-size download targets. Page previews use 480 px transparent WebP derivatives
(quality 88), sufficient for the 160 px frame at 3× density. Regenerate them with
Pillow from the repository root.

```python
from pathlib import Path
from PIL import Image

figures = Path("docs/visuals/figures")
for name in ("metis-guide-chibi", "metis-guide-night"):
    with Image.open(figures / f"{name}.png") as source:
        preview = source.resize((480, 480), Image.Resampling.LANCZOS)
        preview.save(figures / f"{name}.webp", quality=88, method=6)
```

`data-metis-*-src` selects the display derivative; `data-metis-*-full-src`
retains the PNG download. Both sizes keep the same image, alpha and square framing.
Pipeline and judgment SVGs have explicit dark companions generated by `src/render.py`;
shared `docs/assets/figures.js` selects them using the page's manual theme.
Tensor diagrams use their own semantic palette, defined beside the TikZ sources in
`docs/tensor-analysis/src/themes.json`, and export both themes as SVG/PDF/TeX.
