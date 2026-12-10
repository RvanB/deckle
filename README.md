# Deckle

Tools for cleaning and enlarging scanned book pages.

## The app

```sh
uv run python document_cleaner_gui.py scan.png      # edit one image
uv run python document_cleaner_gui.py scans/        # browse a folder
```

The window has two modes, switched in the toolbar: **Library** (**L**) to
browse a folder and work on many images at once, and **Editor** (**D**) to work
on one image, like darktable's lighttable and darkroom.

### Saved stacks

Everything Deckle keeps for an image is saved as you work in a hidden `.deckle`
folder beside it, under the image's name. The scan itself is never changed.

```
scans/
  page-3.jpg
  .deckle/
    page-3.jpg/
      stack.json          the filters and their settings
      preview.jpg         result thumbnail for the library
      01-crop/result.png
      02-paper/result.png, flat.png, selected.png, hints.png
      03-spot/result.png, mask.png
      04-external/result.png, overlay.png
      edits/              working copies opened in other apps
      view/               read-only copies from Open Shown Image In…
```

Each filter's folder holds its result and any mask or hints painted by hand.
Opening the image again brings back its filters, and every stage whose input
and settings are unchanged loads from its folder instead of being worked out
again. The same goes for Render Previews and Export in the library, so a page
rendered there opens at once. A stage is worked out again once anything before
it changes, or the scan itself changes. Correct paper also keeps its paper
estimate, so painting hints or moving the white point after reopening is quick.

An image without a `.deckle` folder opens with no filters. Removing all of an
image's filters removes its folder. Stage images are full-size PNGs, so the
folder can grow to a few times the size of the scan; deleting `.deckle` loses
only the saved filters and stages, never a scan. Stacks saved by earlier
versions in `<image name>.cleanup.json` or a `.2doc` folder are read and moved into `.deckle`.

**Edit › Copy Stack** (Ctrl+Shift+C) and **Paste Stack…** (Ctrl+Shift+V) copy
filters between images, in the editor or the library. **Save Stack as
Recipe…** writes the filters to a `.cleanup-recipe.json` file, and **Apply
Recipe File…** pastes one. Pasting shows each step with a checkbox, and either
replaces the image's filters or adds after them.

Some steps hold work done by hand on one particular image: painted keep-ink and
paper hints in Correct paper, the brush mask of Remove specks or Separate
color, and a rotation or crop box set by hand. These are pasted like any other
step, so every image gets them, with masks stretched to fit. The paste dialog
and the library mark each such step with ⚠ and the image it was made on, so you
can untick it, paste the rest, then add that filter to each image yourself.
Settings measured in pixels (median radius, deblur width, trace accuracy and
speck size) are scaled when pasting onto a scan of a different DPI, so they
stay the same physical size.

### Retouching in Photoshop, GIMP or another app

Add an **External edit** filter where the retouching belongs in the stack.
Pick the app on the card (Photoshop, GIMP, Affinity Photo, Pixelmator Pro and
Krita are found automatically; **Choose…** picks any other, and the choice is
remembered) and click **Open in App**. The app gets a copy of the filter's
input, `.deckle/<image>/edits/edit-….tif`, never the scan or a file Deckle reads.
Edit it and save it in place, keeping the name and the TIFF format. Deckle
notices the save within a second or two.

Only the pixels you changed are kept, as an overlay saved with the stack in
`NN-external/overlay.png`, and they are laid over the filter's input every time
the stack runs. Opening the app again starts from the input with your earlier
edits on it. If you later change a filter before it, the overlay is laid over
the new input, stretched if the size changed, and the card shows ⚠ until you
click **Keep Edit** or fix it in the app. **Discard Edit** removes it. Batch
renders and exports note such out-of-date edits too. Pasting the filter onto
other images copies the overlay, so the paste dialog marks it ⚠ like painted
masks.

An edit that changes the whole page, such as Curves, changes every pixel, so
its overlay is the whole picture and no longer follows changes before it. Use
the built-in filters for tonal changes, and the app for local retouching. If
the app saves the image at another size, the whole edit becomes the overlay.

**File › Open Shown Image In…** (Ctrl+Shift+E) sends a read-only copy of the
image on the After side to an app, to look at or export from. Changes made to
it don't come back; use External edit for that.

### Library

**Open Folder…** (Ctrl+Shift+O) shows the folder's images as thumbnails, with
the number of filters under each and ⚠ when a stack holds hand edits. A
thumbnail shows the rendered result once there is one, or the scan marked *not
rendered* when the stack has changed since. Select images with click,
Shift-click and Ctrl/Cmd-click; double-click one, or **Open in Editor**, to
edit it. The panel lists the selected image's steps and offers Copy Stack,
Paste Stack, Apply Recipe File, Save Stack as Recipe, and Clear Stack.

**Render Previews** runs each selected image's stack in the background to
update its thumbnail. **Export…** runs each stack and writes the chosen files
into one folder (`cleaned/` by default) using a name pattern such as
`{name}-finished`: finished PNGs, layer PNGs, SVG traces, and a print PDF per
image. **Also combine all pages into one PDF** adds a single multi-page PDF in
selection order. Each page keeps its own size from its scan's DPI and
upscaling, and the ink layers can be switched on and off across all pages at
once. Layer files and traces need Separate color as an image's last filter;
other images skip them, and the summary lists which. Progress names the image
and step, and **Cancel** stops after the current step. Batch runs
(`pipeline.py`) call the same filter functions as the editor, and a test
checks that both give identical pixels for the same stack.

### Editor

The editor opens an image with **File > Open Image…** and shows an
optional filter stack along the bottom of the window. Each filter is a card
with its name and settings, so the whole stack is visible at once. Filters run
left to right: each receives the result of the card to its left. Add
**Straighten and crop**, **Denoise**, **Median**, **Deblur scan**, **Upscale**,
**Correct paper**, **Remove specks**, **Separate color** or **External edit** in any order,
including repeated filters. **+ Add filter** inserts after the selected card,
or at the end when no card is selected. Use ◀ and ▶ on a card to reorder it and
✕ to remove it. Changes automatically rebuild the complete page.
While a full-image calculation runs, a processing window names the current
step, for example *Step 2 of 4: Upscaling…*, shows a progress bar, and blocks
filter changes. When a change to an earlier filter would replace painted
masks, the app asks whether to save or discard them.

**Denoise** has OpenCV and optional G'MIC non-local means methods. **Deblur
scan** restores scan blur at the current image size. These are separate
transformations, so their order relative to Upscale is your choice. Upscale
contains only enlargement and its interpolation controls.

**Median** works like Photoshop's Filter › Noise › Median: each pixel becomes
the median of its neighborhood, separately for each color channel. Specks and
noise smaller than the **Radius** disappear while straight edges stay sharp.
Drag the slider for radii up to 100 px, or type up to 500 px. The neighborhood
is a (2 × radius + 1) square, where Photoshop uses a circle; the difference only
shows at large radii.

The upper workspace normally shows **Comparison**: a before and an after
image of the full page. Drag the vertical divider to reveal either one, drag
elsewhere to pan, and use the wheel to zoom. By default it compares the
original with the final result. Use **Before** and **After** to compare any two
points instead, such as the original against the result of one filter, or two
filters' results. Turn on **Selected filter only** to compare the selected
filter's input with its output; the comparison follows as you select other
cards. Filters where you draw or paint on the image (Straighten and crop,
Remove specks, Separate color) switch the upper workspace to an editor for
their input when selected. Use the **Comparison** and **Edit …** buttons to
switch back and forth.

**Straighten and crop** shows its input with the crop box. With **Draw level
line**, drag along a text line, rule, or page edge that should be level or
plumb; the image rotates so the line snaps to the nearer of horizontal or
vertical. Drawing again refines the angle. You can also type a rotation, turn
by 90°, or reset to level.

**Detect skew** levels the page from its lines of text. It finds ink by local
contrast, so yellowed or unevenly lit paper does not matter, and tries angles
up to ±15° for the one where the text rows line up most sharply; on test pages
it is within 0.1°. **Detect for each image** does this every time the filter
runs, so a pasted stack straightens each page by its own text, keeping any
quarter turn. Drawing a level line or typing an angle turns it off, since that
angle belongs to one image. A page without lines of text is left level, and
batch export notes it. **Trim blank rotated corners** keeps the largest
upright rectangle with no blank corners. With **Draw crop box**, drag the area
to keep; changing the rotation resets a drawn crop. The crop is stored as a
fraction of the page, so it stays valid when an earlier filter changes the
resolution. The comparison applies the same geometry to the original so the
two still line up.

Correct paper uses `flatten_paper` and `pick_inks` from `separate.py` in the
background. It estimates the paper color and divides it out, then (with
**Automatic ink selection** on) keeps the marks it recognizes as print and makes
everything else exactly white. Turn **Automatic ink selection** off to keep the
whole flattened page; the white point is then the only threshold.

Selecting Correct paper opens its hint editor above. It shows the result; with
**Highlight clipped pixels** on, removed marks are bright red: spots at least
about 10% darker than the paper that the filter turned white, such as faint
print, show-through, stains, and page edges. Paper mottling, lone specks, and the
thin soft edge trimmed from kept strokes are not marked. Paint
**Keep ink** (green) over print that was removed; painting loosely is fine,
because each stroke keeps only the marks clearly darker than the paper around
it, not the paper under the brush. Paint **Paper** (blue) over stains or marks
that should become white, and **Erase** to remove hints. **Undo stroke**
(Ctrl/Command+Z) and **Clear hints** are on the card. Hints are kept when an
earlier filter changes, and follow the page if its resolution changes.
The **White point** slider clips additional near-white pixels. When Correct
paper's result is the comparison's After image (for example with **Selected
filter only**) and **Highlight clipped pixels** is on, magenta marks
only pixels that the slider would change, updating as you drag; pixels already
pure white are never highlighted. The exported image and later filters use
the clipped result.
Remove specks has a cleanup brush (press **X** to restore source pixels).
Separate color assigns pixels to black-and-white or spot-color masks.
Its brushes use **[** / **]** for brush size and **X** to paint toward the
other layer (on Correct paper, **X** switches between Keep ink and Paper).

**Vector trace (SVG)** on the Separate color card traces either or both layers
to outlines that follow the scan closely rather than simplifying it. Each
outline sits where the ink reaches the **Edge** level (50% of solid ink by
default), found to sub-pixel precision along the edge, so there are no pixel
stair steps. Curves are fitted within the **Accuracy** distance (0.2 px by
default) of that edge, and a point becomes a sharp corner whenever a smooth
curve could not stay within it, so pointed and jagged details stay sharp. Small
bevels and blunted tips caused by antialiasing are restored to their corner.
**Ignore under** leaves out specks and holes smaller than the given area; raise
it to fill the small holes that mottled ink leaves inside strokes. **Show traced
outlines** draws the curves over the masks to check the fit. Checked layers are
preselected in the export dialog, which writes `-black-white.svg` and
`-spot-color.svg` in image pixels: the black-and-white layer filled black, the
spot layer filled with the median color of its solid ink. Separate color must
be the last filter for layer exports.
**File > Export Current Result…** (Ctrl/Command+E) writes the result of the
current stack, computing a current full result first if needed. If Separate color is the last filter, the export dialog also
offers white-backed black-and-white and spot-color PNGs, plus an optional
binary assignment mask, and the vector traces. Choose a folder, file name, and outputs to include.

**Print PDF** writes one page with each ink as **Vector** (traced outlines,
using the Vector trace settings on the Separate color card), **Raster** (the
layer's pixels, lossless), or **Leave out**. The default is vector black and
white over raster spot color. Raster layers sit at the bottom as one image;
vector spot color is drawn over them and vector black on top. Each ink is a PDF
layer that Acrobat and similar viewers can show or hide. **Resolution** sets
the page size: it starts at the scan's DPI (300 if the file doesn't record one
or records 72) multiplied by any upscaling, so a 300 DPI scan upscaled 2×
defaults to 600 DPI at the original physical size. Without Separate color as
the last filter, the PDF holds the finished page as one image.
The image canvases cache tiles, so zooming scales the cached
image instead of rebuilding every tile. Wheel zoom stays under the pointer, and
comparison updates keep the current view. Image processing still uses the existing
NumPy/OpenCV/Pillow functions.

| File | Job |
| --- | --- |
| `document_cleaner_gui.py` | Launch Deckle |
| `document_cleaner_stack.py` | The main window: editor, filter stack and modes |
| `library_view.py` | The library: folder grid, paste, render and export jobs |
| `recipe.py` | Stacks as data, recipe files and the `.deckle` folder |
| `stage_store.py` | Each filter's stored result, for reopening |
| `pipeline.py` | Run a stack without the window, for batches |
| `crop_stage.py`, `median_stage.py`, `external_edit.py` | Filter cards |
| `document_cleaner_qt.py` | Upscale, denoise, deblur, paper and brush filter cards |
| `qt_canvas.py` | Tiled, zoomable image views |
| `document_core.py`, `document_filters.py` | Image operations shared by the filters |
| `document_export.py`, `pdf_export.py`, `vector_trace.py` | PNG, SVG and PDF export, and tracing |
| `separate.py` | Paper and ink separation (also a command-line tool) |
| `upscale.py`, `jpeg_cleanup.py` | Upscaling, deblurring and JPEG cleanup (`upscale.py` is also a command-line tool) |

## Install

Requires Python 3.12 or newer. With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
```

## separate.py: paper and inks

```sh
uv run python separate.py scan.jpg -o out
```

For each scan it writes into the output folder (default: a `separated` folder next to the scan):

- `scan-clean.png`: the page with the paper white
- `scan-transparent.png`: the page with the paper taken away (RGBA). Solid print is fully
  opaque in the ink's own color, and soft edges fade out in that same color.
- `scan-dark-ink.png`, `scan-ink-1.png`, ...: one transparent layer per ink

The line it prints lists the inks it found with their colors. Options:

| Option | Meaning |
| --- | --- |
| `--color NAME=#hex` | Print an ink in another color, for example `--color dark-ink=#000000`. Repeatable. |
| `--add-ink #hex` | An ink that detection missed (it becomes `added-ink-1`, ...). Repeatable. |
| `--edge-sensitivity N` | How readily faint edges count as print (default 1.0). |
| `--keep-marks` | Keep marks that match none of the inks (cracks and stains are removed by default). |
| `--no-layers` | Write only the clean and transparent pages. |
| `-o DIR` | Output folder. |

It accepts several files or whole folders, and one bad file does not stop the rest.

How it works: the paper's color and brightness are estimated and flattened (the paper
estimate is built from Sobel edges and local sampling), ink pixels are picked out, each
ink's color is read from its solid interiors and not from soft edges, and every pixel is
assigned to the ink it fits best. Each ink layer is normalized so its densest part is
100% of the ink's color.

## upscale.py: enlarge without changing scan blur

```sh
uv run python upscale.py page.png --factor 2
```

Enlarges the page without removing blur already present in the scan. Bicubic is
the starting interpolation. A short correction loop averages the enlarged result
back to source-sized pixels and corrects the mismatch introduced by interpolation.
This step uses **no Gaussian scan-blur model** and cannot recover detail missing
from the source. Optional bilateral smoothing runs afterward. It writes `page-x2.png` into an
`upscaled` folder next to the image (or `-o DIR`). Options:

| Option | Meaning |
| --- | --- |
| `--factor 1-4` | Enlargement (1 leaves the image at its original size). |
| `--method` | Initial interpolation: `Bicubic` (default), `Lanczos` or `Linear`. |
| `--no-interpolation-correction` | Use plain interpolation, without matching source-pixel averages. Old name: `--no-deconvolve`. |
| `--bilateral` | Bilateral filter after enlargement. |
| `--deblur-scan` | Separately undo blur already present in the source scan. |
| `--amount N` | Scan blur to undo, in source pixels (with `--deblur-scan`; default: measured). |
| `--passes N` | Scan deblurring passes (with `--deblur-scan`; default: chosen from the blur). |
| `--smoothing N` | Along-stroke smoothing for scan deblurring, 0 to 4 (default 1). |
| `--no-per-letter` | Measure scan blur once for the page, not per letter. |

The default command reports the source-pixel mismatch after the interpolation
correction. When `--deblur-scan` is requested, a separate Gaussian scan model and
Richardson-Lucy restoration are used, and that mode reports its scan reprojection
error. Neither error score alone establishes that fine details look right.

## Tests

```sh
uv run python -m unittest
```
