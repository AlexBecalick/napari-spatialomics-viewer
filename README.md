# napari-compare-xenium-merscope

Napari-based viewer for visualising MERSCOPE and Xenium SpatialData `.zarr`
outputs, either as one standalone dataset or as a simultaneously displayed,
pre-aligned pair. MerXen 10x Atera (whole-transcriptome) stores open as
standalone datasets; paired viewing is MERSCOPE + Xenium only (see
[Atera stores](#atera-stores)).

The viewer opens a single Napari window with a tabbed control panel (tabs across
the top of the right-hand dock): **Gene inspector**, **Cell segmentation**,
**Cell type labels**, **Per cell statistics**, **Draw tissue annotations**,
**Images**, **Dataset loader**, **UMAP**, **Cell groups**, **Zarr metadata**, and **Manual registration**.
A MerXen manual-registration store opens in its own session for placing landmark
pairs or inspecting a registration result (see
[docs/manual_registration_guide.md](docs/manual_registration_guide.md)). With
a supplied dataset it automatically loads all image channels, the Cellpose, ProSeg and
ProSeg hybrid cell segmentations, and all transcripts (rendered as per-gene coloured
points). A busy progress bar with a stage label below the tabs shows what is
loading (image pyramids, cell masks, transcripts, …).

Standalone mode keeps one dataset active at a time. Image channels appear first
as lazy previews while optimized pyramids build in the background, missing
segmentation rasters can be generated and saved to the store, and recent
prepared sessions remain in an LRU cache for fast return visits. Paired mode is
a strict read-only view of already materialized MerXen alignment output; it does
not build registration products or write derived artifacts into either source
store. Prepared transcripts can still use the viewer's external user cache.

## Install

Begin by starting in the root folder of the repository and create a new conda environment from the provided environment file:

```bash
conda env create -f environment.yml
conda activate napari-compare-xenium-merscope
```

For updating an existing Python environment after pulling any new changes to the repo:

```bash
pip install -e .
```

### macOS application bundle

On macOS, installation also provides the tooling used to create a lightweight
application bundle at `~/Applications/Napari Compare Xenium MERSCOPE.app`. The
first `napari-compare-xenium-merscope` launch creates or refreshes this bundle
for the active Python environment, then runs the viewer through its native
Mach-O launcher. The bundle contains an `Info.plist` and `.icns` icon, allowing
the macOS Dock and third-party Dock replacements such as Sidebar to identify the
viewer as an application rather than as a generic Python console script.

The bundle uses the installed environment in place; it does not duplicate the
napari or SpatialData dependencies. Rebuild it explicitly at any time with:

```bash
napari-compare-xenium-merscope-install-macos-app
```

Launching the `.app` from Finder, the Dock, or Sidebar opens with no dataset
loaded and selects the **Dataset loader** tab. Choose one of the two paired
layouts or open a standalone store there (**Load new standalone MERSCOPE /
Xenium / Atera dataset**) by selecting each dataset's `spatialdata.zarr`
folder. The empty canvas points toward these controls and
keeps napari's rotating **Did you know?** tip. The loader retains the ten most
recently opened entries: a standalone store is one entry, while a MERSCOPE and
Xenium pair is saved as one logical entry together with its view mode. Select an
entry and click **Open selected recent dataset** (or double-click it) to reopen
it. Dataset paths passed explicitly on the command line still load immediately.

### Self-contained desktop installers

Self-contained application installers are built by the
`Package desktop applications` GitHub Actions workflow. They include Python,
napari, Qt, SpatialData, and this viewer, so end users do not need to create a
conda environment or run `pip install`.

- macOS produces separate Apple Silicon (`arm64`) and Intel (`x86_64`) `.dmg`
  files. Each contains a native `.app` with the project icon and an Applications
  shortcut for drag-and-drop installation.
- Windows produces an x86-64 Setup `.exe`. It installs for the current user,
  adds a Start Menu entry, and optionally creates a desktop shortcut.
- Linux produces an amd64 `.deb`. It installs the application under `/opt`, a
  command under `/usr/bin`, and a desktop-menu entry with the project icon.

Run the workflow manually from the repository's **Actions** page to obtain its
downloadable artifacts as a test build; that does not publish a release. Native
packages are built and smoke-tested on their target operating systems;
PyInstaller is not a cross-compiler.

Merging a release PR into `main` builds these same installers, tags the release
and publishes it on GitHub with checksums and its [CHANGELOG](CHANGELOG.md)
section as the notes. See [versioning and releases](docs/versioning.md).
`napari-compare-xenium-merscope --version` prints the installed version.

For local package builds, first install the pinned build environment:

```bash
python -m pip install -r packaging/requirements-build.txt
```

Then run `bash packaging/macos/build_macos.sh` on macOS,
`packaging/windows/build_windows.ps1` from PowerShell on Windows, or
`bash packaging/linux/build_linux.sh` on Debian/Ubuntu Linux. The macOS build
script can use `MACOS_SIGNING_IDENTITY` for Developer ID signing and
`MACOS_NOTARY_PROFILE` for an existing `notarytool` keychain profile. Without
project-owned signing credentials, macOS and Windows downloads may show an
unknown-developer or unknown-publisher warning.

## Then Run

Launch without a dataset to choose one in the viewer:

```bash
napari-compare-xenium-merscope
```

Or supply both dataset paths and opt into a paired layout explicitly:

```bash
napari-compare-xenium-merscope \
  --merscope-zarr /path/to/merscope.zarr \
  --xenium-zarr /path/to/xenium.zarr \
  --paired-view side-by-side
```

Open the same pair as a stacked overlay with:

```bash
napari-compare-xenium-merscope \
  --merscope-zarr /path/to/merscope.zarr \
  --xenium-zarr /path/to/xenium.zarr \
  --paired-view stacked-overlay
```

`--paired-view` is used only when both dataset paths are supplied; one path
continues to open the corresponding store in standalone mode. Supplying both
paths without `--paired-view` preserves the original behavior: both stores are
available, but only `--initial-dataset` is displayed at startup.

You can also open just one dataset:

```bash
napari-compare-xenium-merscope --merscope-zarr /path/to/merscope.zarr
napari-compare-xenium-merscope --xenium-zarr /path/to/xenium.zarr
napari-compare-xenium-merscope --atera-zarr /path/to/atera.zarr
```

`--atera-spec-path /path/to/experiment.spatial` overrides the Atera pixel-size
sidecar, like `--xenium-spec-path` does for Xenium. `--atera-zarr` always opens
standalone: combining it with `--merscope-zarr`, `--xenium-zarr` or
`--paired-view` is an error.

Open a MerXen manual-registration store (to place landmarks or inspect a result)
with:

```bash
napari-compare-xenium-merscope --registration-store /path/to/<id>_prepared.zarr
```

`--registration-store` cannot be combined with `--merscope-zarr`,
`--xenium-zarr` or `--atera-zarr`.

### Paired viewing

The **Dataset loader** offers two explicit choices: **Load new paired dataset
side-by-side** and **Load new paired dataset stacked overlay**. Both choices ask
for the MERSCOPE store first and the Xenium store second, then keep both loaded
in the same Napari window with one shared control panel.

- **Side-by-side** places MERSCOPE on the left and Xenium on the right. Pan,
  zoom, and camera navigation are linked, and changing the visibility of an
  image, segmentation, transcript, or other logical layer also changes its
  counterpart. Cell and transcript clicks are resolved at the same aligned
  coordinate and highlighted in both datasets. The Images, Cell segmentation,
  Gene inspector, and shared cell-type controls load, unload, or update both
  platforms together.
- **Stacked overlay** draws both platforms in their common coordinate system on
  one canvas. Every underlying layer has an unambiguous platform-qualified name,
  such as `MERSCOPE | Image | DAPI` or `XENIUM | Segmentation | Cellpose`, and
  each platform layer can be shown or hidden independently.

Use **Switch to side-by-side view** or **Switch to Stacked overlay view** to
change presentation without reopening the stores or rebuilding the layers. The
independent visibility choices made in stacked mode are restored when returning
to it. Per-cell statistic overlays and tissue-annotation creation/export are
unavailable while a pair is active because those tools currently have
single-dataset semantics. The UMAP view works with pairs; see
[Paired UMAPs](#paired-umaps).

Paired viewing supports MERSCOPE + Xenium only. A store whose MerXen metadata
says it is an Atera store (or the other platform of the pair) is refused before
anything is unloaded, with a status-bar message; open Atera stores with the
standalone Atera loader instead.

Paired viewing is deliberately a strict, read-only consumer of MerXen v2
materialized data. The moving MERSCOPE store must contain a complete version-2
`merxen_alignment` manifest, and the fixed Xenium store must contain its matching
`merxen_alignment_pair_reference`. Their pair identity, transform, source
fingerprint, common coordinate system, fixed grid, schemas, and all declared
artifacts must agree and be present. The viewer does not calculate a
registration, rasterize shapes, generate image/label pyramids or outlines, or
write either store in paired mode. If validation reports that a pair is missing,
incomplete, stale, or mismatched, rerun the upstream MerXen materialization and
then reopen both stores.

### Atera stores

MerXen Atera stores (10x whole-transcriptome: about 1.4 billion transcripts,
18k genes and 6.6k control features in one section) open standalone, from
`--atera-zarr`, the **Load new standalone Atera dataset** button, or the recent
list. Images, the vendor cell and nucleus masks, MerXen cell types, the UMAP,
per-cell image statistics and the cell inspector work as for the other
platforms. What differs:

- **Platform detection.** The loader buttons say which platform you expect. A
  store is re-labelled only when its own MerXen metadata says otherwise (see
  [Atera store metadata](#atera-store-metadata)); the status bar then says, for
  example, *Detected Atera store; opening as ATERA.* No dialog is shown, and
  the recent list records the detected platform.
- **Segmentation.** The vendor cell outlines (`atera_cell_boundaries`) load at
  startup. The nucleus mask is listed once, as **Nucleus**, off by default.
  Clicking a nucleus selects the cell named by its `cell_instance_id`, not the
  cell it overlaps most; a nucleus without a cell selects nothing.
- **Transcripts** are never loaded as one table. `--atera-transcript-mode full`
  (default) streams every parquet file once into a nested whole-slide sample of
  `--gene-max-render-points` points (AUTO sizes it from RAM) and tops the
  visible field up to full density when zoomed in. `--atera-transcript-mode
  lazy` shows a 5 um density image of every real gene (control features are
  left out of the image but counted) and reads only the ticked genes at full
  resolution. The overview and its caches are built in a background worker and
  cached outside the store.
- **Gene inspector** opens in selection mode: the list starts empty, you search
  and tick up to 32 genes (each gets its own colour slot), and the 6.6k control
  features fold under one **Control / blank probes** heading with their counts.
  **Show all genes** becomes the **All-transcript overview** switch. Any panel
  above 2,000 features uses the same mode.
- **Cell inspector** shows the cell's table counts at once, then its exact
  assigned transcripts. A cell with thousands of genes shows the top 10 genes
  in the pie plus a labelled "Other" share. A ranked legend beside the pie
  gives their counts and shares. The cell also shows 200 gene rows and at most
  2,000 transcript links. The stored image means are labelled "Atera cell".
- **Not available for Atera:** cortical-depth and distance-from-object
  annotations, and pciSeq sources (their MerXen exports are defined for MERSCOPE
  and Xenium); the disabled controls say why in their tooltips. The bundled
  cell-type marker references cover no whole-transcriptome panel, so the gene
  list is ordered A-Z unless the store embeds a reference. The vendor Azimuth
  annotations and UMAP (`vendor_azimuth_*`, `X_umap_vendor`) are not offered
  yet; the cell types and UMAP come from MerXen.

See [docs/performance_notes.md](docs/performance_notes.md#atera-at-a-glance)
for timings, budgets and memory use.

### Default startup and low-RAM flags

In either workflow, the viewer loads all available image channels, the Cellpose,
ProSeg and ProSeg hybrid segmentations (shown as lazy label outlines), and all
transcripts as per-gene points by default. Per-cell statistic overlays are **not** loaded
automatically and are unavailable in paired mode. Missing segmentations are
skipped. Outline colours match between MERSCOPE and Xenium: **Cellpose green**,
**ProSeg hybrid magenta**, and **ProSeg cyan**.

On low-memory systems you can suppress the startup load of any layer type; each
`--skip-*` flag only skips the *automatic* load — you can still load that layer
manually from its tab.

```bash
napari-compare-xenium-merscope \
  --merscope-zarr /path/to/merscope.zarr \
  --xenium-zarr /path/to/xenium.zarr \
  --skip-images \       # don't auto-load images (load from the Images tab)
  --skip-cellpose \     # don't auto-load the Cellpose mask
  --skip-proseg \       # don't auto-load the ProSeg mask
  --skip-proseg-hybrid \ # don't auto-load the ProSeg hybrid mask
  --skip-transcripts    # don't auto-load transcripts (load from the Gene inspector tab)
```

### Tabs

The tab buttons across the top have a white background and bold black text so
they stand out as the main controls, and they wrap onto extra rows on a narrow
dock so every full name stays readable.

- **Gene inspector** — the transcript view (see below). **Load / reload
  transcripts** restores or builds the per-gene points; **Unload transcripts**
  frees them.
  With a pair active, these actions and the gene filters apply to both platforms.
- **Cell segmentation** — a list of every segmentation key; currently-loaded
  segmentations are shown in **green**. Select one or more and use **Load
  selected cell segmentation** / **Unload selected cell segmentation**. Cellpose
  and ProSeg load automatically at startup. In paired mode, each logical key
  controls its MERSCOPE and Xenium layers together.
- **Per cell statistics** — Channel / Statistic / Colormap dropdowns plus
  **Load / Unload per-cell statistic overlay** (MERSCOPE Cellpose
  quantification). This tab is unavailable in paired mode.
- **Draw tissue annotations** — the cortical-depth drawing tools (see below).
  Selecting this tab automatically expands napari's layer controls so the active
  drawing layer can be edited. Creation, validation, and export controls are
  unavailable in paired mode.
- **Images** — a list of every individual image **channel** (across all image
  elements, for both MERSCOPE and Xenium); currently-loaded channels are shown in
  **green**. Use **Load selected image(s)**, **Load all images**, and **Unload
  selected image(s)**. In paired mode, a channel is one logical slot whose
  available MERSCOPE and Xenium layers are controlled together.
- **Dataset loader** — the MERSCOPE/XENIUM switcher and **Reload Dataset** for a
  standalone session; paired loads disable those single-dataset controls. Use
  **Load new paired dataset side-by-side** or **Load new paired dataset stacked
  overlay** (browse for a MERSCOPE store then a Xenium store), or **Load new
  standalone MERSCOPE / Xenium dataset** (browse for a single store). While a
  pair is active, use the two **Switch to... view** buttons to change layouts.
  Each browser expects the store's `spatialdata.zarr` folder. **Manual
  Registration ▸ Load image data** opens a MerXen `<id>_prepared.zarr` or
  `<run_id>_registered.zarr`; picking such a store with a standalone loader opens
  it here too. **Recently viewed**
  lists up to ten logical entries and persists between launches.
- **Manual registration** — the landmark-registration controls: display modes and
  Flick, crops, coarse alignment, landmarks with live residuals, **Save draft** and
  **Finish labelling**. A result store (`<run_id>_registered.zarr`) is read-only and
  shows the registered image, landmark overlays and the residual table. See
  [docs/manual_registration_guide.md](docs/manual_registration_guide.md). In a
  registration session the dataset switcher, Reload, segmentation, transcript,
  per-cell statistic and annotation tools are disabled.
- **UMAP** — **Open UMAP window** shows the stored UMAP of the cells in an
  optional floating window, with **Cell type source**, **Colour by**, and point
  size controls, plus **Draw region of interest** for lassoing cells in either
  view (see [UMAP view](#umap-view)). With a pair active it shows both
  platforms' UMAPs, one above the other.
- **Cell groups** — click Cellpose masks into named groups of cells that share
  a feature you recognise, then export them with their per-channel statistics
  (see [Cell groups](#cell-groups)). Standalone mode only.
- **HITL seg crops** — draw rectangular regions for a prefilled Cellpose
  correction package, see their estimated cell count, and save the regions.
  The 800–1,200 cell target turns green when reached. Standalone Atera and
  Xenium native views only; see [HITL segmentation crops](#hitl-segmentation-crops).

The left dock is simplified for the spatial-transcriptomics workflow. **Layer
controls** starts collapsed and can be expanded or collapsed with the arrow in
its title. The create-points, create-shapes, create-labels, console, 2D/3D,
axis, and grid buttons are hidden. Delete remains available in standalone mode
but is disabled while a paired grid is active; use the shared unload controls
instead. Delete is also disabled during a manual-registration session. **Reset view to original state** remains available in both modes.

In standalone mode, segmentations display as memory-efficient label outlines.
If a matching label element is already present in the SpatialData store, it is
loaded lazily. If it is missing, the viewer rasterizes the selected polygon
layer chunk by chunk, saves it back to `labels/<shape-key>_labels` in the zarr,
and then displays the label outlines as a lazy multiscale image. Future
standalone runs reuse the saved label layer and only rebuild the lightweight
outline view. Paired mode only reads the materialized labels or outlines named
by the validated MerXen contract and never takes this cache-generation path.

Clicking inside a cell mask highlights that cell (repeated clicks accumulate
highlights). Any visible segmentation mask or cell-type fill permits picking;
hiding ProSeg alone does not disable it. The selected source in **Cell type labels**
determines the inspected cell, its annotation, and its transcript links.

The transcript renderer still uses one real napari Points layer for each marker
symbol behind the scenes, but those implementation layers are hidden from the
layer list. A standalone dataset is presented as one **Genes** row; a paired
dataset is presented as separate **MERSCOPE Genes** and **XENIUM Genes** rows.
Their visibility controls are linked in side-by-side mode and independent in
stacked overlay mode. Shared genes use the same marker and colour in both
platforms. The aggregate rows sit immediately beneath the final visible native
layer. The real gene-layer blocks remain pinned to the bottom of napari's model,
so transcript points sit *below* image and mask layers; toggle image visibility
if you need the spots in front.

The label-cache generation options below apply to standalone mode only. They do
not repair or add files to a paired dataset:

```bash
# Rebuild standalone cached labels instead of reusing existing labels.
napari-compare-xenium-merscope ... --overwrite-labels

# Use smaller chunks while generating standalone labels.
napari-compare-xenium-merscope ... --label-chunk-size 1024
```

Napari's label-contour display width can be adjusted where applicable. This is
a display option and does not create or modify materialized paired outlines:

```bash
# Thicker label outlines in napari.
napari-compare-xenium-merscope ... --label-contour-width 2
```

## Transcripts (Gene inspector)

Transcripts render as real points coloured by gene — not a density raster or a
viewport-sampled subset — because a typical MERSCOPE or Xenium section (~10-20M
transcripts) fits in memory as points. An Atera section (~1.4 billion
transcripts) does not, so it uses a whole-slide sample or a density overview
instead (see [Atera stores](#atera-stores)).

The **Gene inspector** tab loads the full gene panel for the current dataset
alphabetically and gives every gene a unique **colour + marker
shape** shown as a large icon beside its name. Assigned and unassigned transcripts
are shown by default; control/blank probes are hidden. Use **Load / reload
transcripts** to restore or build the panel and **Unload transcripts** to free the
points.

The first transcript load for a dataset builds an external persistent cache;
later loads restore that prepared point store instead of streaming the complete
transcript table twice. Cached coordinates and cell-assignment indexes are
memory-mapped, while display colours remain mutable. The cache is automatically
invalidated when the source point files, selected columns, render cap, random
seed, cell-index option, or marker reference changes. It never writes into the
SpatialData zarr (including in paired mode).

By default the cache is stored in the platform user-cache directory: under
`~/Library/Caches/napari-compare-xenium-merscope/transcripts` on macOS,
`$XDG_CACHE_HOME/napari-compare-xenium-merscope/transcripts` (or
`~/.cache/...`) on Linux, and
`%LOCALAPPDATA%/napari-compare-xenium-merscope/transcripts` on Windows. Set
`NAPARI_COMPARE_TRANSCRIPT_CACHE_DIR` to use another external directory. Delete
that directory to force all transcript caches to be rebuilt.

### pciSeq assignments from MerXen

MerXen's pciSeq finalization publishes separately selectable cell-type and
transcript-assignment sources. Choose a **pciSeq** source for the segmentation
used in the fit; the original clustering and native transcript assignments stay
available. A paired session can display a pciSeq source on just the platform
where it exists, with the other side marked unavailable.

pciSeq cell labels use the all-cell annotation table, including cells excluded
by clustering QC. Its UMAP uses the original clustered subset: a spatially
labelled cell can have no embedding point. The model's **Zero** expression class
is retained as a distinct label, while cells excluded from fitting have no
inferred type. These results are estimates, not independent validation of the
reference labels.

Transcript assignments join the original measured positions by exact transcript
IDs and canonical mask IDs. The viewer never displays the raster-frame
coordinates from pciSeq's CSV export. Source selection switches the transcript
store, its per-cell lookup, and the matching segmentation together. The cache
includes the selected source and analysis identity, so switching assignment
methods cannot restore an index belonging to another result. The assignment
summary distinguishes modelled background from transcripts that were not
modelled, such as genes absent from the reference.

For the moving platform in a paired session, the viewer joins those assignments
onto the store's materialized aligned transcript positions by transcript ID.
This preserves nonrigid alignment without changing the native pciSeq points.
Missing, duplicate, or gene-conflicting IDs are rejected rather than joined to
another transcript.

For an older completed MerXen run, publish its exports once with:

```bash
merxen publish-pciseq-viewer --config pciseq_config.json --results-dir pciseq_results
```

The viewer reads these results from the SpatialData store and does not require
pciSeq or the reference expression matrix in its own environment.

### Transcript controls

Genes are grouped by marker shape into at most 14 napari Points layers, so per-gene
toggles stay fast even with hundreds of genes. Each layer keeps fixed point
buffers and toggles update a per-point visibility mask, avoiding large array and
GPU-buffer rebuilds. Transcript ingestion is bounded and streaming; if the render
cap samples the visible points, cell-click gene summaries remain exact through a
separate compact dictionary-encoded index. The panel offers:

- a per-gene checkbox (with the colour/shape marker) and a **Show all genes** toggle,
- a **Spot size** slider (world microns; spots keep a real size and scale with zoom),
- **Hide background (unassigned) spots** to drop transcripts not assigned to a cell,
- **Show control probes** to include negative-control / blank codewords (hidden by
  default), and a filter box to search the list.

### Grouping genes by cell type

If the SpatialData store carries a **cell-type marker reference** — a
`cell_type_marker_reference` table element (or `broad_cell_type` / `fine_cell_type`
columns / a `cell_type_marker_reference` entry in a table's `uns`) mapping each
non-control gene to a broad and fine cell type — the Gene inspector uses it to
group the list. **Order genes by** offers three modes:

- **Broad cell type** (default when a reference is present): genes are grouped
  under broad-type headings in alphabetical order. Each broad type gets its own
  distinct colour; genes within a group share that colour as slightly different
  shades (with different marker shapes) so they stay individually distinguishable.
- **Fine cell type**: genes are grouped by fine subtype, ordered by broad then
  fine. Fine subtypes of the same broad type get nearby hues (and so read as
  related), while unrelated broad types stay far apart in colour.
- **A–Z**: one flat, alphabetical list that keeps whichever colours (broad or
  fine) were last applied and annotates each gene with its broad / fine type.

Marker shapes are stable across all three modes, so only the colours change when
switching — the same transcript keeps its shape. Without a reference the panel
falls back to the flat alphabetical rainbow (only **A–Z** is available). The
bundled catalogue has no whole-transcriptome (Atera) reference.

Reference discovery is panel-based rather than sample-name-based. The viewer
checks, in order, an embedded `cell_type_marker_reference` table, JSON/CSV
sidecars beside the store (and one directory above it), and the bundled
catalogue in `src/napari_compare_xenium_merscope/resources/`. Bundled entries
are accepted only when their fingerprint exactly matches the store's complete
non-control gene panel. Hover over an ordering button to see the selected source
and coverage. Partially mapped biological genes appear under **Unclassified**,
separately from control/codeword probes.

The catalogue contains portable JSON and CSV references for the P-series
MERSCOPE and Xenium panels, the HM3 and MS1 panels, and the Vizgen 815-gene mouse-brain
panel. Rebuild the portable files with `scripts/build_marker_reference_catalog.py`
and inject one into one or more SpatialData stores with
`scripts/inject_marker_reference.py`. Set
`NAPARI_COMPARE_MARKER_REFERENCE_DIR` to add an external catalogue directory.

### Cell inspector

For whole-panel hippocampal RCA, **SEA-AD · subclass (all predictions)** and
**Allen · supercluster (all predictions)** show the saved raw calls, including
cells whose accepted annotations are unresolved. Accepted annotations remain
separate choices. **Minimum bootstrap support** starts at 0%, showing every
available prediction. Raising it leaves below-cut-off cells grey on UMAP and
unfilled in the spatial overlay. The cut-off is shared between the Cell type
labels and UMAP tabs and filters the bootstrap vote fraction at the selected
level. It does not modify saved labels or the acceptance policy.

The cell inspector shows raw calls, bootstrap support, support along the chosen
hierarchy, acceptance status, and up to five saved candidates including the
winner. Fewer candidates are shown when fewer received support. **Bootstrap
support measures stability, not biological probability**; subclass alternatives
compete within the selected parent class. Candidate scores are not renormalized.
Zero-expression objects retain no expression-based prediction. Earlier exports
with raw labels and scores already support the display cut-off; enriched exports
also expose the saved candidate lists. No annotation or UMAP rerun is needed.
The spatial view also includes saved raw predictions for expressed cells excluded
from clustering QC. Their exact mask IDs join to the matching source table;
accepted clustering labels and the UMAP's original cell set stay unchanged.

Hovering over the canvas reports world `x`/`y`, the cell ID under the cursor,
and its broad and fine cell-type annotations in napari's status bar. This
readout remains active whether or not the Cell inspector dock is open. Clicking
a cell adds its exact transcript and image summary to that dock; the broad and
fine annotations appear directly below the Cell ID using the same colours as
the corresponding entries in the **Cell type labels** panel. Choosing another
**Colour by** level also shows that level's label. Changing segmentation rematches
selected cells by greatest polygon overlap and rebuilds their summaries.

ProSeg and pciSeq use their registered transcript assignments. Cellpose and
in-mask sources count measured transcripts inside the selected polygon. These
inspector assignments follow **Cell type labels** independently of the Gene
inspector's assignment-source control.

Mean intensities come from the stored Cellpose image quantification, using the
Cellpose polygon with the greatest positive overlap with the selected cell. The
matched Cellpose ID is shown alongside the measurements; unmatched cells remain
unavailable. Older stores without quantification fall back to measuring loaded
images within the matched Cellpose mask. The compact bottom dock grows to fit
labels and intensities; the shorter transcript list scrolls independently.

Manual registration uses a single viewport filling the control-panel height,
with scrolling available when the window is too small for the form. Optional
crop controls expand via **Crop settings**. Mouse-wheel gestures do not edit
numeric registration values. Inactive tabs and the inspector do not force the
window to remain tall; the inspector can scroll when screen space is limited.
The Genes control follows the last visible layer row as layers are added or
removed. Layer rows use the available dock height before scrolling. Cell panels
size their statistics to their content and their gene columns to the initially
visible rows. Long gene names farther down the list remain available through
that list's horizontal scrollbar without widening the whole cell panel. Home
sits beside the bin in the left toolbar at the same size.

Inspector updates reuse existing panels and highlight layers, preserve the
active layer, and keep the custom dock titlebar instead of swapping native
titlebars on visibility changes. Inspector updates do not activate or raise
the dock, to preserve the current macOS full-screen Space.

Cell inspection reuses a matching loaded transcript index when available;
otherwise it reads the selected cell's assignments instead of constructing a
second index for the whole store. Both standalone and paired cell statistics
load in background workers, with a loading panel shown immediately.

```bash
napari-compare-xenium-merscope ... \
  --gene-spot-size 2.0 \            # initial world-micron spot size
  --gene-hide-background \          # start with background spots hidden
  --gene-show-controls \            # start with control/blank probes shown
  --gene-max-render-points 40000000 # subsample cap for very large panels
```

For Atera stores, `--gene-max-render-points` is the whole-slide sample budget.
Unset, it is AUTO: half the RAM over about 200 B per point. `0` means every
transcript, and a memory guard clamps any budget to 85% of RAM.
`--atera-transcript-mode lazy` instead shows a density overview and loads only
the ticked genes, and `--atera-viewport-max-points` (default 20M) caps the
full-density top-up of the visible field. `--atera-overview-max-points`
(default 40M, `0` = off) caps what the All-transcript overview draws: a nested
sub-sample of the loaded sample, so the all-genes view stays smooth while
ticked genes keep the whole budget. The Gene inspector has the same controls
(Mode, Point budget, All-genes cap, Viewport cap), with a Reload button. See `docs/performance_notes.md` for timings.

Loading jobs are cancellable and duplicate requests are coalesced. These optional
limits tune reuse and storage concurrency:

```bash
napari-compare-xenium-merscope ... \
  --session-cache-gb 4 \
  --background-io-workers 2
```

See [docs/performance_notes.md](docs/performance_notes.md) for cache details and
the synthetic transcript-store benchmark.

### Zoomed-out appearance (spots and outlines)

Transcript spots have a real micron size and scale with zoom. napari otherwise
clamps every spot to a **2px minimum on screen**, so when zoomed out millions of
spots stay 2px and blanket the view into a solid mass. Two defaults address this:

- `--gene-min-canvas-px` (default `0`) drops that minimum so spots shrink with
  zoom instead of staying a fixed 2px. Raise it (e.g. `1`) if you want spots more
  visible at extreme zoom-out.
- `--gene-antialiasing` (default `1`) lets sub-pixel spots contribute partial
  opacity, so dense regions read darker than sparse ones and tissue structure
  (e.g. cortical layering) shows through when zoomed out. Set `--gene-antialiasing 0`
  for hard-edged spots if antialiasing costs too much on your GPU.

Label outlines use crisp `nearest` interpolation at every zoom by default, with
no filter change during navigation. Their cached coarse levels store fractional
coverage of the full-resolution boundary, so very thin outlines fade
proportionally instead of becoming fully opaque, oversized blocks when napari
switches pyramid levels. A square-root opacity curve keeps partially covered
boundaries readable and reduces the brightness difference between ordinary
lines and intersections. `--label-interpolation linear` remains available as
an explicit compatibility option.

Lazy raster viewport reads run asynchronously by default, so obsolete image and
segmentation requests are cancelled instead of blocking camera input. Use
`--disable-async-slicing` only as a compatibility fallback.

### Scale bar

Once a dataset has loaded, a scale bar appears in the bottom-right corner of the
canvas. It remains hidden on the empty launch screen. Its length is fixed at
about a quarter of the canvas width; as you zoom, the **bar stays the same size**
and only its **label** changes to show how many microns it currently spans (large
bold white text with a black outline).

## Zarr metadata

The **Zarr metadata** button at the top of the right-hand controls opens a
read-only text tree of the active SpatialData object. Expand or collapse branches
to inspect images, labels, points, shapes, tables, and attributes, including table
`obs`, `var`, and nested `uns` entries. Elements omitted from the viewer's loaded
object are browsed directly from the backing Zarr store, with their stored encoding
and attributes visible. Lazy transcript frames show their column types.

Images, matrices, and table columns show shape, data type, and other available
metadata only; the explorer never renders images or reads array values. Long
collections are paged in groups of 100; expand **Show more…** to continue. Reads run in the background as branches open. **Collapse all** folds the
tree, and **Refresh** rebuilds it from the current object and store. In paired
mode, MERSCOPE and XENIUM appear one below the other, with independent expansion
and collapse in either layout.

## UMAP view

The **UMAP** tab opens a floating window with the UMAP embedding MerXen stores
in each clustering table (`obsm['X_umap']` of `table_*_clustering_squidpy`).
Only that array and the cell-id column are read, so opening it takes about a
second even for ~170k cells. The window can be closed and reopened at any time
and stays above the viewer.

- **Cell type source** picks which clustering's UMAP is shown (ProSeg hybrid,
  ProSeg reseg, ProSeg in-mask, Cellpose, or the original segmentation). Only
  sources with a stored UMAP are offered.
- **Colour by** offers stored cell-type levels (including **Broad cell type**,
  **Fine cell type** and the Allen hierarchy described below), or a
  **Per-cell statistic** (Channel / Statistic / Colormap, as on the Per cell
  statistics tab). Cell-type colours are identical to the **Cell type labels**
  masks. Statistics use the same 1st–99th percentile clipping as the spatial
  overlay, so a cell has the same colour in both views. The statistics are
  measured on the Cellpose masks, so choosing one switches the UMAP to the
  Cellpose clustering.
- With **Follow the Cell type labels and Per cell statistics tabs** ticked
  (the default), the UMAP follows those tabs. Clicking a source, **Broad**, or
  **Fine** on Cell type labels, or **Load per-cell statistic overlay** on Per
  cell statistics, recolours the UMAP to match. Cell types unticked on the
  Cell type labels tab are dimmed in the UMAP.
- Selection is linked both ways. Cells clicked in the spatial view are ringed
  in the UMAP in their highlight colour. Clicking a point in the UMAP selects
  that cell in the spatial view: it gets a boundary highlight and a Cell
  inspector panel, and the view pans to it (untick **Centre the spatial view
  on cells picked in the UMAP** to turn off the panning). When the UMAP's source
  uses different masks from the cell inspector (e.g. a Cellpose UMAP while
  **Cell type labels** selects ProSeg), the selection is matched by location: the cell
  whose mask contains the other cell's centre.

Scroll to zoom, drag to pan, and double-click (or **Reset view**) to fit the
embedding. Hovering a point shows its cell ID and its label or value.

### Allen / MAPMYCELLS cell-type hierarchy

MerXen's reference-based annotation and `map_first` clustering outputs are
supported in **Cell type labels** and **UMAP**, including the default
`table_MOSAIK_proseg_hybrid_clustering_squidpy` table joined to
`MOSAIK_proseg_hybrid` masks. Named runs such as
`table_MOSAIK_proseg_hybrid_clustering_squidpy_mapfirst` are also discovered.
When several runs coexist, the viewer prefers an unsuffixed table with Allen
annotation columns, then an annotated `_mapfirst` table, then other annotated
suffixes in alphabetical order (for example `_m8` before `_m8_state`). Legacy
unsuffixed tables remain the fallback. Labels and UMAP always use the same
selected table; its name appears under the UMAP title. Other segmentations can
expose the same levels when their own clustering tables contain them.

Choose **ProSeg hybrid** under **Cell type source**, then a stored **Colour by**
level. **Allen · final assignment** displays `ct_final_name`, the deepest
confident assignment selected by MerXen. Depending on species and output,
additional choices include lineage, broad type, class, neurotransmitter,
supercluster, subclass, SEA-AD subclass, and optional report-only cluster or
supertype. These read their corresponding `ct_<level>_name` columns. Individual
level names are displayed as stored, including candidates that MerXen may mark
as low confidence; use **final assignment** for its resolved calls.

Only levels with at least one non-missing label are offered. Missing cells stay
transparent in the spatial fill and appear as **Unannotated** in UMAP; the
viewer never substitutes a coarser label for a missing Allen level. Older stores
retain their Broad/Fine choices. Stores without these annotations or a UMAP
cannot select the corresponding new options.

The selected level drives the spatial fill, UMAP colours, hover labels, type
filters, and region-of-interest summaries. In paired mode the same type has the
same colour in both platforms and both views. Spatial fills offer levels shared
by both stores; paired UMAPs can show a level available in either store, with
unannotated points in the other. Changing source or dataset removes unavailable
choices and falls back to an available level.

### Regions of interest

Click **Draw region of interest** in the UMAP tab, then hold the mouse button
and drag around cells, either in the spatial view or in the UMAP window.
Releasing the button closes the outline with a straight line from the last
point back to the first. Each press of the button draws one region; the
button then switches off again so dragging pans as usual (click it again
while drawing to cancel).

- **Which cells.** A region drawn in the spatial view takes the cells whose
  mask centre lies inside it. A region drawn in the UMAP takes the points
  inside it. Only cells with a UMAP row from the current cell type source
  count, so both views show the same set. Outlines that cross themselves
  keep both loops.
- **Spatial view.** The region's cells get a thick white outline around
  their masks, drawn as a single raster layer (`Region of interest | cells`)
  however many cells are selected. No Cell inspector panels, transcript
  links or per-cell shapes are added, so selecting tens of thousands of
  cells stays fast. A region drawn in the spatial view also keeps its drawn
  outline (`Region of interest | outline`).
- **UMAP.** Cells outside the region are muted grey and drawn behind it. A
  panel on the right shows a donut chart of the region's make-up by the
  current level (broad or fine cell type) with the total in the middle, and
  a table of counts and percentages per type. When colouring by a per-cell
  statistic, it also compares the region's mean with the whole UMAP.
- **Changing the source.** A spatial region is re-evaluated against the new
  source's cells and masks. A region drawn in the UMAP is cleared, because
  its outline only means something on the embedding it was drawn on.

**Clear region of interest** (in the tab or the UMAP window) removes the
region from both views. Individual cell selections are independent of
regions and keep working as before.

### Paired UMAPs

With a MERSCOPE/Xenium pair open, the UMAP window shows two UMAPs, one above
the other: **MERSCOPE** on top and **Xenium** below. Each one comes from its
own store's clustering table for the chosen cell type source. The two UMAPs are
not harmonised, so each is only ever compared with its own spatial view.

- **Colours.** Both UMAPs use the palette of the paired Cell type labels fill,
  built over both stores' labels, so a cell type has the same colour in both
  UMAPs and both spatial panes. The Cell type labels tab's source, level and
  ticks sync as in standalone mode. Per-cell statistics are unavailable for
  pairs.
- **Selecting cells.** A spatial click already selects the cells of both
  stores at the same aligned point; each UMAP rings its own store's cell.
  Clicking a point in one UMAP selects only that store's cell.
- **Regions drawn in the spatial view.** An outline drawn in either pane (or
  on the stacked canvas) is drawn identically in both panes. The stores share
  the aligned MerXen coordinate system, so the outline covers the same tissue
  in both. Each store's cells inside it are outlined on its own masks,
  emphasised in its own UMAP, and summarised in its own pie chart.
- **Regions drawn in a UMAP.** These apply to that modality only. Circling
  cells in the MERSCOPE UMAP outlines only MERSCOPE cells in the spatial view,
  shows only the MERSCOPE pie, and clears any region shown for Xenium.

The region layers are registered with the paired layout as
`<PLATFORM> | Annotation | Region of interest | …` (outline and cells), so they
follow side-by-side/stacked switching like every other paired layer. Clicking
**Draw region of interest** does the one-off preparation up front (a second or
so on large pairs), so the drawing itself stays smooth.

## Cell groups

The **Cell groups** tab builds hand-curated groups of cells, for example cells
with a swollen soma or a bright inclusion, and exports them as a table. Groups
use the **Cellpose** masks (`shapes/MOSAIK_cellpose`), the segmentation the
stored per-cell image statistics are measured on.

1. Click **Pick cells for group**. A group named `Group 1` is created if none
   exists. While picking is on, a click in the spatial view toggles the Cellpose
   cell under the cursor in the selected group instead of opening the Cell
   inspector. Click the button again to return to normal inspection.
2. **New group** adds another group; select a group in the list to send
   clicks to it. Each group is outlined in its own colour in a
   `Cell group | <name>` layer, which can be hidden from the layer list.
3. Clicking a grouped cell again removes it from the selected group only. A
   cell can belong to several groups; the status line lists the other groups
   it is already in. Where groups overlap, their outlines coincide and the
   upper layer hides the lower one, so toggle a group's layer to see the
   other. **Rename** (or double-click), **Clear cells**, and **Delete group**
   manage the selected group.
4. **Export groups to CSV…** writes one row per cell and group, so a cell in
   two groups appears twice with identical statistics:

   | column | content |
   |---|---|
   | `group` | group name |
   | `dataset`, `store` | `MERSCOPE`/`XENIUM` and the full store path |
   | `segmentation` | `MOSAIK_cellpose` |
   | `label_id` | Cellpose mask id (the label raster value and `obs/label_id` of the quantification table) |
   | `centroid_x_um`, `centroid_y_um`, `area_um2` | from the mask polygon, in the store's micron frame |
   | `<channel>__<statistic>` | every statistic in `table_MOSAIK_cellpose_image_quantification` (for MerXen: min, median, mean, max, iqr per channel) |

   Channels that occur in more than one image are prefixed with the image key,
   such as `post_xenium_if__DAPI__mean`. Statistics are read from the stored
   table, not recomputed from the images. Without that table the export
   keeps the identity and geometry columns only. Cells without a table row
   have empty statistic cells, and the status line reports how many there were.

Groups stay in memory for each store while the viewer is open, so switching
to another dataset and back restores them. To keep them between sessions,
export them and use **Load groups from CSV…** later. Loading merges the file
into the current groups by name, and reports label ids that are not Cellpose
cells of the open store. Clicks follow the display rotation, so the selected
cell is the one under the cursor when the view is rotated. Grouping is
unavailable in paired mode.

## HITL segmentation crops

Choose **HITL seg crops** in the right-hand Viewer Controls. No Python console
or MerXen installation is required in the viewer environment.

1. Open the same native Atera or Xenium store used for the segmentation, and
   display its native morphology image. Aligned/paired/registration views are
   not crop-selection frames.
2. Click **Load crop setup…** and select `roi_context.json` from the MerXen
   annotation package (or `merxen cellpose-hitl-prepare-rois`). The viewer checks
   the source identity and remembers matching setups. It also discovers
   `merxen_hitl_roi_context.json` inside the store or `roi_context.json` beside it.
   Copying an unchanged store to the laptop retains its source identity.
3. Click **Add rectangular crop**, then click and drag across the image. One
   rectangle is added per button press. Crops can have different widths and
   heights; use at least 256 native pixels on each axis and keep each crop
   entirely inside one cyan guide. These guides preserve the original model's
   image-normalization context.
4. Each crop appears in the list with its physical size and estimated Cellpose
   cell count. Select a row to select its rectangle, drag/resize with the Shapes
   selection tool, or use **Remove selected crop**. Rotation and overlapping
   crops must be corrected before saving.
5. The total estimates **unique nonzero Cellpose labels** touching the selected
   regions, including partial edge cells. Shared labels count once overall.
   Reads happen in the background and only access the selected native mask
   windows; no transcript scan or full-slide mask computation is needed. The
   target turns green from **800 through 1,200**. This is a starting-mask estimate;
   missing/false masks will change the final manually annotated count. Stores
   without native Cellpose masks show that the estimate is unavailable rather
   than substituting vendor masks.
6. Click **Save areas and prepare annotation**. The viewer creates a fresh
   `hitl-<timestamp>-<id>/` folder beside the SpatialData Zarr, containing the
   crop images, current Cellpose masks, prepared training arrays and guide.
   Keep `hitl_export_settings.json` beside the loaded `roi_context.json` (an
   existing pilot's `manifest.json` is also supported). Current MerXen Atera
   outputs contain the density image and display pyramids inside SpatialData.
   The viewer loads **Transcript density** automatically and HITL uses that
   embedded image without asking for another file. For older stores, matching
   separate `transcript_density.zarr` discovery/the file picker remain available.
   Both paths verify the density recipe/grid and avoid regenerating density.
7. Select a crop and press **Annotate cell masks**. The first time, choose the
   Python executable in a separate **Cellpose 4.2.1.1** GUI environment using
   **Choose Cellpose environment…**. MerXen provides its generated
   `requirements/requirements.hitl-gui.lock` for installing that environment.
   The viewer stays in its own environment; drawing works offline on CPU.
8. Correct every visible cell in the launched Cellpose window, following the
   package's `annotation-guide.md`. Press **Ctrl+S**, even if no edit was needed,
   then close Cellpose. The crop turns **green** only after a successful native
   mask save. Closing without saving or a failed write leaves it pending.
   The viewer selects the next unfinished crop and prompts you to continue.
9. At completion, the viewer shows the saved folder and its relative server
   destination: **`annotations/<package-id>/` under `MERXEN_HITL_ROOT`**. Copy
   the whole folder unchanged. MerXen can then start at **`train_cellpose`**
   with `training-template.json`, species and a unique custom model name.
   The model is saved under `models/<unique-model-name>/` and can be selected
   by name in future runs without training again.

For Atera, channel order is **DAPI, 18S RNA, transcript density** when the setup
selects density (standard Gaussian σ 0.15 µm). Two-stain packages keep an empty
third model slot. Annotation never changes the source Zarr or original masks.
Model inputs retain the original full-tile normalization; do not replace them
with display images or train inside the drawing GUI.

Use **Open annotation package…** to resume after restarting, or to annotate an
automatically selected MerXen pilot. This works without loading the full sample.
Older packages are copied into a new managed folder with existing mask edits
preserved; open/save each crop once to establish verified completion. Keep
uncertainty notes in `review.tsv`; the viewer preserves them. Keep one editing
window per crop and close it before reopening the same crop.

See MerXen's [managed annotation and training guide](https://github.com/bourdenxlab/MerXen/blob/feature/atera-support/docs/hitl/managed-annotation-training.md)
for environment setup, server transfer, train→segment parameters and named-model
reuse. Newly trained models remain candidates until evaluated independently.

**Save regions only…** retains the remote-export option: write a new GeoJSON,
export it with MerXen's rectangle-enabled `cellpose-hitl-export`, then open the
resulting package in this tab. Use **Start new crop selection** to create another
package; exported selections are locked to preserve their training inputs.

The saved GeoJSON carries native-pixel coordinates, source/grid identity and
`merxen_hitl_regions_version: 2`. Use the corresponding MerXen exporter with
rectangle support; older square-only exporters refuse these rectangles.
Selection never changes the source data, existing masks or training inputs.
Unexported selections are retained per store while switching datasets in the
running viewer. Save them before closing. Exported packages retain progress
on disk and can be reopened later.

## Data Assumptions

In standalone mode, MERSCOPE images are placed in microns with the inverse of
the micron-to-mosaic-pixel transform, taken from the first of:

1. `--merscope-transform-path`, when that file exists;
2. `micron_to_mosaic_pixel_transform.csv` inside the zarr directory, then beside
   it (the zarr's parent folder);
3. the `global` transformation of `shapes/merscope_cell_boundaries` in the zarr
   (read from metadata only). The SpatialData MERSCOPE reader stores the same
   matrix there, so MerXen's published stores need no CSV.

The log names the source used. Only when none is usable does the viewer fall
back to `0.108 um/px` with no translation, with a warning: images are then
offset from masks and transcripts unless the mosaic origin is (0, 0) um.
Viewer-built label caches rasterized under a transform that places them more
than 1 um from the current one are rebuilt.

In standalone mode, Xenium inputs may include `experiment.xenium` either inside
the zarr directory or beside it. If missing, the viewer falls back to `0.2125
um/px`.

Standalone SpatialData stores should contain points for transcripts, images for
channel display, and either vector `shapes` or raster `labels` for
segmentations. Paired mode does not use the standalone transform fallbacks or
infer equivalent elements: it requires the exact common coordinate system,
fixed grid, and materialized artifact mappings declared by a valid MerXen v2
pair.

### Atera store metadata

**Platform detection.** Only two sources are authoritative, in this order: the
root `zarr.json` attribute `merxen_schema.platform`, then `platform` in
`merxen_native_latest.json`. They may re-label a store opened through another
platform's button, a recent entry or the CLI. Weaker clues inside the store
(the `merxen_atera` root attribute, `atera/experiment.spatial`,
`experiment.xenium`, the MERSCOPE transform CSV, the platforms' original
`shapes/*_cell_boundaries`) are used only when nothing authoritative names a
platform, and never override the platform you chose. Files beside the store are
never detection evidence. A manual-registration store is recognised first.

**Pixel size**, first usable of:

1. `--atera-spec-path`, when it exists and has a `pixel_size` (a missing or
   unreadable file is logged and skipped);
2. `atera/experiment_override.spatial`, then `atera/experiment.spatial`, then
   `experiment.spatial`, inside the zarr directory and then beside it;
3. `merxen_atera.experiment.pixel_size` in the root attributes (with a
   warning);
4. the `global` scale of `shapes/atera_cell_boundaries` (with a warning).

With none of these the store is refused rather than guessed. A Xenium spec path
never scales an Atera store.

**What the viewer writes.** The vendor masks and MerXen's label aliases
(`atera_cell_boundaries_labels`, `atera_nucleus_labels`, hard links to the
vendor `cell_labels` / `nucleus_labels`) and every payload element are never
modified or replaced; a label-cache rebuild that would touch them is refused.
As for other standalone stores, the viewer may add its own derived image
pyramids, label pyramids and outlines (`_napari_compare_*` elements). The
transcript sample, density overview, code-range map and cell-to-tile map live
in the external transcript cache, never in the store.

**Transcripts and ids.** Transcripts are read directly from the per-tile
parquet files with `pyarrow`, guided by MerXen's
`merxen_atera_points_index.json` (validated against the parquet footers before
use). Cells are keyed by their `instance_id` (`original_assignment` on the
transcripts); nuclei are joined to cells through `cell_instance_id`, never by
their own ids.

### Manual-registration stores

A manual-registration store is image-only SpatialData written by MerXen. The viewer
recognises it only by the root attribute `merxen_manual_registration_store`. The viewer
writes only the root attribute `merxen_manual_registration` (landmarks, crops and coarse
alignment), under the lock file `<store>.merxen-write.lock`; it keeps a backup of every
previous payload in `<store>.landmark-history/` and an unsaved-work draft in the user's
application-data folder. It may add the private overview pyramid
`images/_napari_compare_imgpyr__<key>__ds4` when MerXen did not, under the same lock (a busy
or read-only store is shown with a runtime pyramid instead); it never modifies image
pixels. Coordinates in the attribute are full-resolution pixel coordinates of each original
image (an integer is a pixel centre); matrices map moving to reference (the Xenium Explorer
convention). Image-only stores without points skip the transcript autoload.

## Cortical-depth annotations for MerXen

For a complete step-by-step workflow, see
[docs/cortical_depth_annotation_guide.md](docs/cortical_depth_annotation_guide.md).

The same tab also supports named polygon objects for MerXen's
`distance_from_object` stage. Enter an object name (for example, `Amyloid
plaques`), create its polygon layer, draw one polygon per object, then validate
and export a combined object GeoJSON. Existing object GeoJSON can be loaded to
continue editing while preserving IDs. See
[docs/distance_object_annotation_guide.md](docs/distance_object_annotation_guide.md).

The **Draw tissue annotations** tab holds the cortical-depth tools. Click
**Create Drawing Layers** to add one editable napari Shapes layer for each
MerXen cortical-depth input role. Draw in the same visible coordinate frame as
the SpatialData cells/transcripts, then click **Validate Annotations** or
**Export Combined GeoJSON**.

The exporter writes a single GeoJSON `FeatureCollection` with MerXen role
labels. Napari stores shape vertices as `(y, x)`; export converts them back to
GeoJSON `[x, y]` and does not otherwise transform, scale, flip, normalize, or
rotate coordinates.

Use **Current Tissue Piece** to choose the `tissue_piece_id` for each cortical
piece. New pia, WM, exclusion, and ribbon shapes inherit the selected piece ID.
Use **New Piece** for another independent tissue piece and **Apply Piece To
Selection** to relabel selected existing shapes.

For a mouse section that MerXen's `register_ccf` stage matched to the Allen
atlas, **Show Region Borders** draws the atlas regions, and in red the folds and
damage the stage left out, and **Load Pia/WM Lines** opens the automatic lines
for correction
([guide](docs/cortical_depth_annotation_guide.md#start-from-the-automatic-lines)).

Otherwise draw the required inputs first (the tissue edge is optional when every
piece has a cortical ribbon):

1. **Tissue edge**: on `side`, draw exactly one tissue-edge path. It may be an
   open U-shaped path with sharp corners or a closed box-like path around the
   tissue. It is global, not piece-specific.
2. **Pial boundary**: on `pia`, draw one open path per tissue piece along the
   pial surface. This is cortical depth 0 for depth pieces. A pial-only piece is
   allowed and is exported as `piece_mode: mask_qc_only`.
3. **Gray/white boundary**: on `wm`, draw one open path for each tissue piece
   that has gray/white matter. This is cortical depth 1. A WM line without a pia
   line for the same `tissue_piece_id` is invalid.

Optional inputs improve QC and geometry handling:

4. **Snap to edge**: use **Snap Boundaries To Edge** after drawing the edge,
   pia, and optional WM paths. This moves pia/WM endpoints to their nearest
   position on the single tissue edge.
5. **Exclusion polygons**: on `exclusion`, draw simple polygons around tears,
   folds, vessels, debris, or artifacts to subtract from the cortical ribbon.
   Keep exclusions inside the ribbon when possible and avoid touching the pia or
   WM boundaries unless the artifact really opens to the tissue edge.
6. **Full cortical ribbon**: on `ribbon`, draw a complete simple polygon or
   polygons for a piece when edge + pia + optional WM does not unambiguously
   define the usable cortical ribbon. Pial-only pieces with ambiguous geometry
   require an explicit ribbon polygon.

Validation blocks export when required lines are missing, lines are closed or
empty, polygon coordinates are invalid, or coordinates contain non-finite
values. It also blocks multiple edge lines and WM-only pieces, and warns about
pial/WM crossings, endpoints far from the tissue edge, overlapping piece
polygons, exclusions touching pia/WM or lying outside their own piece, and a
missing tissue edge that other MerXen stages would need.

Use the exported combined GeoJSON in MerXen samplesheets with:

```csv
xenium_cortical_depth_annotation_geojson
merscope_cortical_depth_annotation_geojson
```

Generic single-platform rows may also use:

```csv
cortical_depth_annotation_geojson
```

For the separate-file export, point MerXen at the generated files with
platform-prefixed columns such as `xenium_pial_boundary_geojson`,
`xenium_wm_boundary_geojson`, `xenium_side_boundaries_geojson`,
`xenium_exclusion_masks_geojson`, and `xenium_cortical_ribbon_geojson`; use
`merscope_` for MERSCOPE rows.

## Development

```bash
pytest
```

Every pull request that changes what users run adds an entry under
`## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md); CI checks this (label a PR
`skip-changelog` when users would notice nothing). See
[versioning and releases](docs/versioning.md).

The Atera tests use a small synthetic store (`tests/atera_stores.py`). A few
read-only checks against a real MerXen Atera store run only when
`NAPARI_COMPARE_ATERA_STORE` points at one:

```bash
NAPARI_COMPARE_ATERA_STORE=/path/to/atera/latest_spatialdata.zarr pytest tests/test_atera_real_store.py
```

### Saved dataset rotation

Use the Rotation slider or angle field below the layer list to rotate the display.
Click **Save** beside the angle to restore it the next time you open that dataset.
Angles are stored in local viewer settings using the full dataset path; an aligned
MERSCOPE/Xenium pair has its own shared saved angle. Moving a store to a new path
starts with zero rotation. To clear a saved rotation, set the angle to 0° and save.
Rotation is set to 0° and disabled while a manual-registration session is open;
registration layers are never rotated by this control.
Source images, coordinates, and Zarr stores are never modified. Region drawing
follows the rotated display while selecting cells in their original coordinate frame.

Xenium stores prepared by MerXen can include a red **Transcript density** image
as an annotation guide. The **HITL seg crops** setup remains DAPI + 18S RNA;
viewing density does not add it to the model inputs. Download the complete store
to retain its embedded crop setup and density pyramids.
