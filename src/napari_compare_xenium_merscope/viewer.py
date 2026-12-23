#!/usr/bin/env python3
"""
Interactive Napari viewer for comparing MERSCOPE and Xenium SpatialData outputs.

Atera stores open standalone (paired viewing is MERSCOPE + Xenium only); their
transcripts are read lazily from parquet by ``atera_transcripts`` and wired in
by ``atera_viewer``.

Features:
- Single viewer with dataset switcher (MERSCOPE/XENIUM/ATERA).
- All image channels as separate image layers in micron coordinates.
- All shape keys as separate polygon layers with deterministic colors.
- Assigned vs unassigned transcript layers from points['assignment']-style columns.
"""

from __future__ import annotations

import argparse
import colorsys
import gc
import hashlib
import html
import json
import logging
import re
import shutil
import sys
import time
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, RLock, Semaphore
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
import pandas as pd
import xarray as xr

try:
    import dask
    import dask.array as da

    dask.config.set({"dataframe.query-planning": True})
except Exception:
    dask = None
    da = None

warnings.filterwarnings(
    "ignore",
    message="The legacy Dask DataFrame implementation is deprecated and will be removed in a future version.*",
    category=FutureWarning,
    module="dask\\.dataframe",
)


def _ignore_macos_zarr_metadata_warning() -> None:
    # Finder creates .DS_Store inside folders, including otherwise valid Zarr stores.
    warnings.filterwarnings(
        "ignore",
        message=r"^Object at (?:.*/)?\.DS_Store is not recognized as a component of a Zarr hierarchy\.$",
        category=UserWarning,
        module=r"zarr\.core\.group",
    )


_ignore_macos_zarr_metadata_warning()

import spatialdata as sd
import zarr
from napari.components import ViewerModel
from napari.utils.colormaps import Colormap, DirectLabelColormap, ensure_colormap
from packaging.version import InvalidVersion, Version
from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.models.pyramids_utils import dask_arrays_to_datatree
from spatialdata.transformations import Affine
from spatialdata.transformations import set_transformation

try:
    import napari
except ImportError:
    print(
        "ERROR: napari is not installed in this environment.\n"
        "Install it with: pip install 'napari[all]' or conda install napari",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from qtpy.QtCore import (
        QAbstractListModel,
        QEvent,
        QModelIndex,
        QObject,
        QPoint,
        QPointF,
        QRect,
        QRectF,
        QSettings,
        QSize,
        QStandardPaths,
        Qt,
        QTimer,
        Signal,
    )
    from qtpy.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetricsF,
        QIcon,
        QPainter,
        QPainterPath,
        QPalette,
        QPen,
        QPixmap,
        QPolygonF,
        QTextDocument,
    )
    from qtpy.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QButtonGroup,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLayout,
        QLineEdit,
        QListView,
        QListWidget,
        QListWidgetItem,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QStackedWidget,
        QStyle,
        QStyledItemDelegate,
        QToolButton,
        QVBoxLayout,
        QWidget,
        QWidgetItem,
    )
except ImportError:
    print(
        "ERROR: qtpy is required for the Napari dock widget.\n"
        "Install it with: pip install qtpy",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    import psutil
except Exception:
    psutil = None

try:
    from napari.qt.threading import thread_worker
except Exception:  # pragma: no cover - depends on the installed napari runtime
    thread_worker = None

from .manual_registration_controller import REGISTRATION_DATASET, ManualRegistrationController
from .atera_transcripts import (
    ASSIGNMENT_COLUMN as ATERA_ASSIGNMENT_COLUMN,
    AteraTranscriptEngine,
    indexed_cell_transcripts,
)
from .transcript_cache import load_atera_cell_tiles
from .atera_viewer import (
    ATERA_MODE_FULL,
    ATERA_MODE_LAZY,
    ATERA_TRANSCRIPT_MODES,
    DEFAULT_ATERA_OVERVIEW_MAX_POINTS,
    DEFAULT_ATERA_TRANSCRIPT_MODE,
    DEFAULT_ATERA_VIEWPORT_MAX_POINTS,
    ATERA_GENES_PROGRESS_KEY,
    ATERA_VIEWPORT_PROGRESS_KEY,
    AteraTranscriptMixin,
)
from .progress import ProgressDisplay, ProgressReporter
from .fast_points import FastPoints
from .manual_registration_model import LAYER_METADATA_KEY, STORE_ATTR
from .platforms import (
    ATERA,
    GENE_PANEL_MODE_FULL,
    GENE_PANEL_MODE_SELECTION,
    GENE_SELECTION_SLOT_CAP,
    MERSCOPE,
    PAIRED_PLATFORMS,
    PIXEL_TRANSFORM_MERSCOPE_AFFINE,
    PIXEL_TRANSFORM_SPEC_FILE,
    XENIUM,
    detect_store_platform,
    find_platform_spec,
    gene_panel_mode_for,
    find_spec_path,
    standalone_platforms,
    supported_platforms,
)
from .manual_registration_store import (
    StoreBusyError,
    read_root_attrs,
    read_store_descriptor,
    store_write_lock,
)
from .manual_registration_widget import ManualRegistrationWidget
from .spatialdata_explorer import SpatialDataExplorerWidget
from .hitl_crop_widget import HitlCropWidget
from .hitl_crops import SpatialImageSource
from .cell_groups import (
    CELL_GROUP_SHAPE_KEY,
    CellGroup,
    CellGroupWidget,
    cell_group_layer_name,
    cell_group_table,
    cellpose_statistics_for_labels,
    next_cell_group_color,
    next_cell_group_name,
    read_cell_groups_csv,
)
from .dask_cache import install_thread_safe_napari_dask_cache
from .cell_umap import (
    UMAP_LASSO_MIN_STEP_PX,
    UMAP_ROI_COLOR,
    CellUmapEmbedding,
    UmapControlWidget,
    UmapWindow,
    categorical_umap_colouring,
    cell_id_to_int,
    cell_ids_as_int64,
    cell_type_source_label,
    continuous_umap_colouring,
    emphasise_rows,
    labels_for_cell_ids,
    load_cell_umap,
    cell_umap_available,
    points_in_polygon,
    statistic_joins_source,
    summarise_roi_labels,
    values_for_cell_ids,
)
from .paired_data import (
    PairedDataContract,
    PairedDataContractError,
    SegmentationProfile,
    resolve_paired_data_contract,
)
from .paired_views import (
    LayerIdentity,
    LayerSlotKey,
    PairedLayerRegistry,
    PairedViewInvariantError,
    ViewMode,
    layer_identity_from_layer,
)
from .transcript_cache import (
    load_transcript_payload,
    make_transcript_cache_request,
    save_transcript_payload,
)
from .utils import (
    CELLPOSE_LABEL_KEY,
    CONTROL_GROUP_TITLE,
    CELLPOSE_QUANTIFICATION_TABLE_KEY,
    CELLPOSE_SHAPE_KEY,
    CELLPOSE_VALUE_BINS,
    CORTICAL_DEPTH_DEFAULT_PIECE_ID,
    CORTICAL_DEPTH_PIECE_ID_PROPERTY,
    CORTICAL_DEPTH_ROLE_ORDER,
    CORTICAL_DEPTH_ROLE_SPECS,
    OBJECT_ID_PROPERTY,
    ObjectAnnotationShapeInput,
    GeneSlotAllocator,
    GeneVisual,
    GENE_MARKER_SYMBOLS,
    CellTranscriptIndex,
    CorticalDepthAnnotationExport,
    CorticalDepthShapeInput,
    DERIVED_CACHE_ATTR,
    LABEL_CACHE_ATTR,
    MaskQuantification,
    discover_mask_quantification,
    hidden_vendor_label_keys,
    is_vendor_label_marker,
    vendor_label_alias_markers,
    assign_gene_visuals,
    build_cell_type_gene_visuals,
    build_cell_type_color_dict,
    build_assignment_color_schemes,
    cell_type_levels,
    CELL_TYPE_LEVEL_LABELS,
    BOOTSTRAP_PREDICTION_STEMS,
    CELL_TYPE_SOURCES,
    cell_type_source,
    assignment_source_points,
    assignment_points_in_display_frame,
    cell_type_shape_key_for_source,
    load_cell_type_assignments,
    resolve_cell_type_marker_reference,
    build_cell_transcript_index,
    is_control_gene,
    open_zarr_group_unconsolidated,
    table_cell_gene_counts,
    table_cell_control_total,
    darken_rgba,
    mean_intensity_in_polygon,
    normalize_cell_key,
    pick_cell_at_point,
    ranked_gene_counts,
    affine_matrix_from_px_to_um,
    aligned_raster_transformation,
    standalone_element_keys,
    build_binned_label_color_dict,
    ATLAS_CORTICAL_LINES_NAME,
    ATLAS_FLAGGED_AREAS_NAME,
    ATLAS_REGION_LEVELS,
    build_cortical_depth_annotation_geojson,
    build_object_annotation_geojson,
    build_gene_point_groups,
    build_napari_affine_from_px_to_um,
    cellpose_quantification_features,
    cellpose_cell_mean_intensities,
    cellpose_quantification_channel_labels,
    cellpose_quantification_table_available,
    cellpose_value_clip_range,
    channel_labels,
    derived_image_pyramid_cache_key,
    derived_label_pyramid_cache_key,
    derived_outline_cache_key,
    ensure_cyx,
    find_atlas_file,
    first_existing_col,
    lighten_colors,
    get_scale0_dataarray,
    gene_marker_symbol_label,
    image_scale_dataarrays,
    is_derived_cache_key,
    label_outline_mask_chunk,
    layer_name_prefix,
    load_cellpose_quantification_values,
    make_layer_name,
    matching_layer_names,
    merscope_transform_csv_candidates,
    napari_affine_from_transformation,
    pixel_window_global_bounds,
    query_geometries_for_bounds,
    read_atlas_region_geojson,
    read_flagged_area_geojson,
    read_cortical_depth_annotation_geojson,
    read_object_annotation_geojson,
    rasterize_geometries_chunk,
    raster_display_transformation,
    resolve_dataset_mask_affine,
    resolve_gene_column,
    snap_cortical_depth_boundaries_to_edge,
    write_cortical_depth_annotation_geojson,
    write_cortical_depth_separate_geojsons,
    write_object_annotation_geojson,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("napari_compare")
logging.getLogger("ome_zarr").setLevel(logging.WARNING)
logging.getLogger("ome_zarr.reader").setLevel(logging.WARNING)
logging.getLogger("ome_zarr.io").setLevel(logging.WARNING)
logging.getLogger("ome_zarr.scale").setLevel(logging.WARNING)
logging.getLogger("ome_zarr.format").setLevel(logging.WARNING)


class _OmeZarrLabelParentWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not (
            record.name == "ome_zarr.reader"
            and message.startswith("no parent found for")
            and "ome_zarr.reader.Label" in message
        )


logging.getLogger("ome_zarr.reader").addFilter(_OmeZarrLabelParentWarningFilter())


@dataclass(frozen=True)
class DatasetConfig:
    """One dataset the viewer can open.

    ``name`` is the presentation/dataset key (a platform name for every store the
    loader opens). ``platform`` names the registry platform when it differs from
    or is not implied by ``name``. ``spec_path`` is the pixel-size sidecar for
    spec-file platforms; ``xenium_spec_path`` stays as the XENIUM compatibility
    alias and feeds ``spec_path`` for XENIUM.
    """

    name: str
    zarr_path: Path
    merscope_transform_path: Path | None = None
    xenium_spec_path: Path | None = None
    platform: str | None = None
    spec_path: Path | None = None

    @property
    def effective_platform(self) -> str:
        """The registry platform this dataset is opened as (``platform``, else ``name``)."""
        return str(self.platform or self.name).upper()


def dataset_config_for(platform: str, zarr_path: Path, args=None) -> DatasetConfig:
    """Build a :class:`DatasetConfig` applying only ``platform``'s own CLI overrides.

    ``--merscope-transform-path`` applies to MERSCOPE, ``--xenium-spec-path`` to
    XENIUM and ``--atera-spec-path`` to ATERA, so a Xenium spec never scales an
    Atera store.
    """
    platform = str(platform).upper()
    zarr_path = Path(zarr_path)
    merscope_transform_path = getattr(args, "merscope_transform_path", None)
    xenium_spec_path = getattr(args, "xenium_spec_path", None)
    atera_spec_path = getattr(args, "atera_spec_path", None)
    if platform == MERSCOPE:
        return DatasetConfig(
            name=platform,
            zarr_path=zarr_path,
            merscope_transform_path=merscope_transform_path,
            platform=platform,
        )
    if platform == XENIUM:
        return DatasetConfig(
            name=platform,
            zarr_path=zarr_path,
            xenium_spec_path=xenium_spec_path,
            platform=platform,
            spec_path=xenium_spec_path,
        )
    if platform == ATERA:
        return DatasetConfig(
            name=platform,
            zarr_path=zarr_path,
            platform=platform,
            spec_path=atera_spec_path,
        )
    return DatasetConfig(
        name=platform,
        zarr_path=zarr_path,
        merscope_transform_path=merscope_transform_path,
        xenium_spec_path=xenium_spec_path,
    )


def platform_display_name(platform: str) -> str:
    """Registry display name for ``platform`` (the name itself when unknown)."""
    spec = find_platform_spec(platform)
    return spec.display_name if spec is not None else str(platform)


def uses_lazy_transcripts(platform: object) -> bool:
    """Whether ``platform`` must never build the eager whole-store transcript index."""
    spec = find_platform_spec(platform)
    return bool(spec is not None and spec.lazy_transcripts)


@dataclass
class DatasetSession:
    """Prepared, reusable non-visual state for one dataset."""

    dataset: str
    config: DatasetConfig
    sdata: object
    images_sdata: object | None
    x_transform: tuple[float, float, float]
    y_transform: tuple[float, float, float]
    segmentation_keys: list[str]
    image_keys: list[str]
    image_channels: list[tuple[str, str]]
    cellpose_channels: list[str] = field(default_factory=list)
    cellpose_statistics: list[str] = field(default_factory=list)
    cellpose_values_available: bool = False
    #: The per-cell image-statistics table the statistic options come from
    #: (Cellpose for MOSAIK stores, e.g. the Atera cell-boundary table otherwise).
    quantification: MaskQuantification | None = None
    cell_type_available: dict[str, bool] = field(default_factory=dict)
    umap_available: dict[str, bool] = field(default_factory=dict)
    gene_payload: dict | None = None
    label_specs: dict[str, dict] = field(default_factory=dict)
    last_used: float = field(default_factory=time.monotonic)

    def estimated_bytes(self) -> int:
        """Best-effort size of prepared in-memory arrays retained for reuse."""
        payload = self.gene_payload or {}
        store = payload.get("store")
        if store is None:
            return 0
        arrays = list(getattr(store, "group_coords", ())) + list(
            getattr(store, "group_colors", ())
        )
        index = getattr(store, "cell_transcript_index", None)
        if index is not None:
            arrays.extend((index.coords_yx, index.gene_codes))
        return int(sum(int(getattr(array, "nbytes", 0)) for array in arrays))


@dataclass(frozen=True)
class PairedImageSource:
    """One platform's SpatialData image/channel backing a logical image slot."""

    platform: str
    image_key: str
    channel: str


@dataclass(frozen=True)
class PairedImageSlot:
    """A channel-level image control shared by the two aligned platforms."""

    key: str
    label: str
    sources: tuple[PairedImageSource, ...]

    def source_for(self, platform: str) -> PairedImageSource | None:
        wanted = str(platform).upper()
        return next(
            (source for source in self.sources if source.platform == wanted),
            None,
        )


@dataclass
class PairedDatasetSession:
    """Validated, viewer-ready state for one simultaneous aligned pair."""

    configs: dict[str, DatasetConfig]
    sdata: dict[str, object]
    contract: PairedDataContract
    view_mode: ViewMode
    image_slots: tuple[PairedImageSlot, ...]
    segmentation_keys: tuple[str, ...]
    loaded_segmentations: set[str] = field(default_factory=set)
    loaded_image_slots: set[str] = field(default_factory=set)



@dataclass
class GeneInspectorState:
    """Live state for the per-gene transcript renderer of one dataset."""

    dataset: str
    points_key: str
    store: object                      # utils.GenePointStore
    gene_visuals: dict                 # gene -> utils.GeneVisual
    layer_names: list[str]             # one napari Points layer per symbol group
    enabled_genes: set                 # genes currently shown
    spot_size: float
    hide_assigned: bool = False
    hide_background: bool = False
    show_controls: bool = False
    rebuild_timer: QTimer | None = None
    pending_groups: set | None = None
    highlighted_genes: list | None = None
    group_display_ranges: list[list[tuple[int, int, str]]] | None = None
    # Fixed-size per-layer masks.  Gene/filter toggles update these booleans and
    # assign ``Points.shown`` instead of reallocating coordinate/colour arrays.
    group_shown_masks: list[np.ndarray] | None = None
    #: Cell-type marker metadata + the two precomputed visual schemes. When
    #: ``reference`` is None the panel has no metadata and only flat A–Z ordering
    #: (the legacy rainbow) is offered. ``ordering`` is the list layout the user
    #: picked (coarse/fine/alphabetical); ``color_kind`` is which scheme's colours
    #: are currently painted on the points (A–Z keeps whichever was last applied).
    reference: dict | None = None
    reference_source: str = ""
    reference_summary: str = ""
    broad_ordering_available: bool = False
    fine_ordering_available: bool = False
    coarse_scheme: object | None = None       # utils.GeneVisualScheme
    fine_scheme: object | None = None          # utils.GeneVisualScheme
    ordering: str = "coarse"
    color_kind: str = "coarse"
    colour_by_assignment: bool = False
    # Paired viewing presents one shared control surface over the union of both
    # panels while each state continues to own only its platform's point arrays.
    # These remain ``None`` for standalone datasets.
    panel_genes: list[str] | None = None
    panel_gene_counts: dict[str, int] | None = None
    panel_control_genes: set[str] | None = None
    assignment_source: str = "native"
    analysis_id: str = ""
    #: ``"full"`` lists and shows every gene; ``"selection"`` (Atera, or a panel
    #: above GENE_SELECTION_MODE_FEATURE_THRESHOLD features) starts empty and
    #: gives each ticked gene one of ``slot_allocator.cap`` colour slots.
    panel_mode: str = GENE_PANEL_MODE_FULL
    slot_allocator: object | None = None       # utils.GeneSlotAllocator
    #: Selection mode's "All-transcript overview": every real gene drawn in its
    #: scheme colour regardless of the selection.
    overview_visible: bool = False
    #: Atera lazy-engine context (atera_viewer.AteraTranscriptContext), else None.
    atera: object | None = None
    #: Token of the chunked layer creation still adding this state's layers.
    layer_chain: object | None = None


@dataclass
class CellTypeOverlayState:
    """Live state for the cell-type mask-fill overlay of one dataset.

    One dataset can colour one segmentation at a time. ``assignments`` and the
    two colour ``schemes`` are cached per segmentation so switching broad/fine or
    toggling a type recolours without re-reading the store. ``enabled`` holds the
    labels currently shown for the active ``kind`` (broad/fine tracked
    separately, so switching levels preserves each level's tick state).
    """

    dataset: str
    #: Absolute store path whose assignments are cached in this state. Dataset
    #: names are reused when the loader opens another MERSCOPE/XENIUM store, so
    #: the name alone is not a safe cache identity.
    store_path: str | None = None
    segmentation: str = "proseg"
    kind: str = "broad"
    opacity: float = 0.95
    layer_name: str | None = None
    label_key: str | None = None
    #: segmentation -> utils.CellTypeAssignments (None means "looked up, absent").
    assignments: dict = field(default_factory=dict)
    #: segmentation -> {"broad": CellTypeColorScheme, "fine": CellTypeColorScheme}.
    schemes: dict = field(default_factory=dict)
    #: segmentation -> {"broad": set(enabled labels), "fine": set(enabled labels)}.
    enabled: dict = field(default_factory=dict)
    #: segmentation -> normalized cell id -> (broad label, fine label).
    annotation_lookup: dict = field(default_factory=dict)
    available_levels: dict = field(default_factory=dict)
    min_bootstrap: float = 0.0


@dataclass
class UmapView:
    """Per-store half of the UMAP state: one per platform in a paired session.

    ``dataset`` names the store (``MERSCOPE``/``XENIUM``) and keys its cell-type
    state, selections and panel. Embeddings, joined labels and the region of
    interest describe one store's cells, so they live here rather than on the
    shared :class:`CellUmapState`.
    """

    dataset: str
    #: source -> CellUmapEmbedding (None means "looked up, no UMAP stored").
    embeddings: dict = field(default_factory=dict)
    #: Analysis identity for each memoized source, independent of table names.
    source_identities: dict = field(default_factory=dict)
    #: (source, kind, id(assignments)) -> per-row labels joined to the embedding.
    label_cache: dict = field(default_factory=dict)
    #: (source, cell id text) -> embedding row for cross-segmentation selections.
    row_cache: dict = field(default_factory=dict)
    #: mask shape key -> (cell ids, centroid x, centroid y) for spatial lassos.
    centroids: dict = field(default_factory=dict)
    #: The lassoed region of interest over this store's cells, if any.
    roi: "UmapRoi | None" = None
    #: source -> whether this store has that source's clustering table.
    available_sources: dict = field(default_factory=dict)


@dataclass
class CellUmapState:
    """Live state for the floating UMAP view.

    Display settings are shared; per-store data lives in ``views``: one
    :class:`UmapView` for a standalone dataset, or MERSCOPE and XENIUM when
    ``dataset == "PAIRED"``. ``source`` is a :data:`utils.CELL_TYPE_SOURCES` key
    naming whose clustering table's ``obsm['X_umap']`` is shown. ``colour_by`` is
    ``"broad"``, ``"fine"`` or ``"statistic"`` (a Cellpose per-cell statistic,
    standalone MERSCOPE only, which joins only the Cellpose clustering).
    """

    dataset: str
    #: Absolute store path(s) of the views, the cache identity of this state.
    store_path: tuple = ()
    source: str = "proseg"
    colour_by: str = "broad"
    channel: str = ""
    statistic: str = ""
    colormap: str = "viridis"
    #: source -> whether any view has that source's clustering table.
    available_sources: dict = field(default_factory=dict)
    statistics_available: bool = False
    #: Mask the per-cell statistics were measured on (Cellpose unless the store
    #: carries another quantification, e.g. Atera's atera_cell_boundaries).
    statistics_shape_key: str = CELLPOSE_SHAPE_KEY
    #: (channel, statistic) -> (label_ids, values, (clip_low, clip_high)) or None.
    statistic_values: dict = field(default_factory=dict)
    views: dict = field(default_factory=dict)
    #: (source, assignment ids) -> one palette spanning both paired stores.
    paired_schemes: dict = field(default_factory=dict)

    @property
    def paired(self) -> bool:
        return self.dataset == "PAIRED"

    @property
    def primary(self) -> UmapView:
        return next(iter(self.views.values()))

    # Standalone conveniences: the single view's data.
    @property
    def embeddings(self) -> dict:
        return self.primary.embeddings

    @property
    def roi(self) -> "UmapRoi | None":
        return self.primary.roi

    @roi.setter
    def roi(self, value) -> None:
        self.primary.roi = value


@dataclass
class UmapRoi:
    """A lassoed region: its outline, where it was drawn, and the cells inside.

    ``space`` is ``"spatial"`` (``polygon`` in world microns, x/y) or ``"umap"``
    (UMAP units). ``rows`` index the ``source`` embedding (``None`` until that
    embedding is loaded); ``cell_ids`` are the same cells' mask ids.
    """

    space: str
    polygon: np.ndarray
    source: str
    rows: np.ndarray | None = None
    cell_ids: np.ndarray | None = None


DEFAULT_GENE_SPOT_SIZE = 0.5
MAX_RECENT_DATASETS = 10
RECENT_DATASETS_SETTINGS_KEY = "dataset_loader/recent_datasets"
REGISTRATION_RECENT_KIND = "registration"
REGISTRATION_APP_DIR_NAME = "napari-compare-xenium-merscope"
REGISTRATION_CACHE_LOCK_TIMEOUT_S = 30.0
REGISTRATION_PROGRESS_KEY = "registration"
#: Progress stage of the Qt-thread gene-layer creation (one chunk per group).
GENE_LAYERS_PROGRESS_KEY = "gene_layers"
#: Stores at least this large create their gene layers one group per event-loop
#: turn (0 disables chunking).  Below it the build is fast enough to stay atomic.
GENE_LAYER_CHUNK_MIN_POINTS = 5_000_000
GENE_LAYER_CHUNK_DELAY_MS = 15
# How often a finished gene-layer chain re-checks a pending dataset switch.
GENE_LAYER_SWITCH_POLL_MS = 100
REGISTRATION_IMAGES_STATUS = (
    "Channels of a registration session are in the layer list; show or hide them there."
)
#: a started save is never cancelled: it must report its result so the controller can clear its save state
_UNCANCELLED_REGISTRATION_KEYS = frozenset({"registration_save"})
GENE_HIGHLIGHT_SPOT_SIZE = 2.0
GENE_SPOT_SIZE_MIN = 0.1
GENE_SPOT_SIZE_MAX = 5.0
GENE_SPOT_SIZE_STEP = 0.1
DEFAULT_GENE_MAX_RENDER_POINTS = 40_000_000
GENE_REBUILD_DEBOUNCE_MS = 60
GENE_ASSIGNED_RGBA = np.array((1.0, 1.0, 0.0, 1.0), dtype=np.float32)
GENE_UNASSIGNED_RGBA = np.array((1.0, 0.0, 0.0, 1.0), dtype=np.float32)
GENE_STATUS_SYMBOL_GLYPHS = {
    "disc": "●",
    "ring": "○",
    "square": "■",
    "diamond": "◆",
    "cross": "+",
    "x": "×",
    "triangle_up": "▲",
    "triangle_down": "▼",
    "star": "★",
    "arrow": "▲",
    "tailed_arrow": "▲",
    "hbar": "▬",
    "vbar": "▌",
    "clobber": "✣",
}

# A small final overview level is cheap to retain and gives rapid zoom-out a
# ready fallback instead of repeatedly exposing unloaded black edge tiles.
SYNTHETIC_IMAGE_PYRAMID_MIN_SIZE = 1024
SYNTHETIC_IMAGE_PYRAMID_MAX_LEVELS = 10
# A viewer-built label raster is reused only while the current pixel->micron
# transform places it within this distance of where it was rasterized. Larger
# drift (e.g. a cache built with the old untranslated 0.108 um/px fallback on a
# store whose mosaic origin is not (0, 0)) forces a rebuild.
LABEL_CACHE_TRANSFORM_TOLERANCE_UM = 1.0
# Raster layers use napari's bounded opportunistic RAM cache. At startup we
# replace its thread-unsafe callback bookkeeping with ThreadSafeDaskCache so
# concurrent layers retain hot chunks without Cache._posttask races.
NAPARI_DASK_CACHE_ENABLED = True
LABEL_OUTLINE_PYRAMID_MIN_SIZE = 1024
LABEL_OUTLINE_PYRAMID_MAX_LEVELS = 10
RASTER_DISPLAY_TILE_SIZE = 1024
OUTLINE_COVERAGE_MAX = 255
# Square-root tone mapping keeps partially covered coarse boundary pixels
# readable without making every non-zero pixel fully opaque.
OUTLINE_COVERAGE_GAMMA = 0.5
# v2: the label-pyramid cache format changed from base+coarse to coarse-only
# (the base is re-prepended at display time in _build_cellpose_label_display).
# A v1 cache still stores the full-res base as its finest level, which would
# duplicate the base and give napari a non-decreasing multiscale pyramid, so
# bump the version to force stale v1 caches to rebuild.
DERIVED_CACHE_VERSION = 2
CORTICAL_DEPTH_LAYER_TYPE = "cortical_depth"
CORTICAL_DEPTH_LAYER_COLORS = {
    "pia": "#00d5ff",
    "wm": "#ffb000",
    "side": "#ff5da2",
    "exclusion": "#ff3333",
    "ribbon": "#00d084",
}
CORTICAL_DEPTH_FILL_COLORS = {
    "pia": "transparent",
    "wm": "transparent",
    "side": "transparent",
    "exclusion": [1.0, 0.2, 0.2, 0.20],
    "ribbon": [0.0, 0.8, 0.5, 0.12],
}
CORTICAL_DEPTH_PIECE_ROLES = ("pia", "wm", "exclusion", "ribbon")
ATLAS_REGIONS_LAYER_TYPE = "atlas_regions"
ATLAS_FLAGGED_LAYER_TYPE = "atlas_flagged_tissue"
ATLAS_FLAGGED_COLOR = "#ff3030"
ATLAS_FLAGGED_FILL_COLOR = "#ff303033"
#: Outlines smaller than this (um2) get no acronym, so labels stay readable.
ATLAS_LABEL_MIN_AREA_UM2 = 60_000.0
#: Line width (um) that stays visible when a whole section is on screen.
ATLAS_EDGE_WIDTH_UM = 12.0
DISTANCE_OBJECT_LAYER_TYPE = "distance_object"
ATLAS_REGIONS_TOOLTIP = (
    "Borders from MerXen's register_ccf stage, and in red the folds, damage and loose tissue it left out. "
    "Hide or show them in the layer list."
)
ATLAS_LINES_TOOLTIP = "Load the automatic lines of MerXen's register_ccf stage, or a saved GeoJSON, for editing."
DISTANCE_OBJECT_EDGE_COLOR = "#ff4fd8"
DISTANCE_OBJECT_FILL_COLOR = "#ff4fd833"

# -- Cell inspector (click a segmentation mask to summarise its cell) --------
CELL_INSPECTOR_BOUNDARY_LAYER = "Cell inspector | selected boundary"
CELL_INSPECTOR_LINKS_LAYER = "Cell inspector | transcript links"
#: Distinct border colours cycled across simultaneously-highlighted cells; each
#: cell's boundary and its Cell ID text in the bottom bar share the same colour.
CELL_HIGHLIGHT_COLORS = (
    "#ffe14d",  # yellow
    "#4dd2ff",  # cyan
    "#ff6ec7",  # pink
    "#7cff4d",  # green
    "#ff9f40",  # orange
    "#b48cff",  # violet
    "#ff5d5d",  # red
    "#4dffd0",  # teal
)
#: The selected-cell outline is drawn in micron (data) units so it scales with
#: zoom exactly like the rasterised mask outlines. Its width is the mask outline
#: width scaled by this factor, so it always reads as marginally thicker than the
#: surrounding cells' outlines. The fallback (in microns) is only used when no
#: mask outline layer is loaded to measure against.
CELL_BOUNDARY_WIDTH_FACTOR = 1.6
CELL_BOUNDARY_FALLBACK_WIDTH_UM = 0.3
#: Region-of-interest layers: the drawn outline, and a Labels layer outlining
#: every cell inside it (one raster layer however many cells are selected).
#: Standalone layers use these names; a pair registers one per platform in the
#: ``annotation`` slot below (drawn above selections and never cleared with them).
ROI_OUTLINE_LAYER = "Region of interest | outline"
ROI_CELLS_LAYER = "Region of interest | cells"
ROI_PAIRED_ROLE = "annotation"
ROI_PAIRED_ELEMENT = "region_of_interest"
ROI_OUTLINE_CANVAS_PX = 2.0
ROI_CELL_CONTOUR_PX = 3
CELL_LINK_COLOR = (1.0, 1.0, 1.0, 0.35)
CELL_LINK_WIDTH = 0.25
CELL_PIE_SLICE_DARKEN = 0.6
#: WTA-scale caps of the cell inspector.  Below them the output is unchanged:
#: a cell with more genes gets the top genes plus one neutral 'Other' slice,
#: a list footer, and an evenly spaced subset of links.  The pie's top genes
#: are exactly the ranked legend's rows, so both 'Other' shares agree.
CELL_PIE_MAX_SLICES = 10
CELL_GENE_LIST_MAX_ROWS = 200
CELL_LINKS_MAX_PER_CELL = 2_000
CELL_OTHER_SLICE_RGBA = (0.42, 0.45, 0.50, 1.0)
#: Ranked legend beside a capped (WTA) cell's pie: the top genes with counts
#: and shares as horizontal bars, then the 'Other' share.  A capped pie draws a
#: gene glyph only on slices at least this wide, so thin slices stay clean.
CELL_PIE_LEGEND_ROWS = CELL_PIE_MAX_SLICES
CELL_PIE_MIN_GLYPH_DEG = 8.0
#: Maximum canvas movement still treated as an inspection click. Hit-testing
#: transcripts and cell polygons is deferred until release; moving farther than
#: this makes the gesture a pure napari pan with no synchronous pick work.
INSPECT_CLICK_DRAG_THRESHOLD_PX = 4.0
#: Cell masks whose GeoDataFrames are preferred targets for a mask click, most
#: specific first. ProSeg is the primary target named in the feature request.
CELL_INSPECTOR_SHAPE_PREFERENCE = ("proseg", "cellpose", "cell")


class _RegistrationTaskCancelled(RuntimeError):
    """Raised inside a registration worker whose task was superseded or cancelled."""


def startup_selection(segmentation_source: str) -> tuple[str, ...]:
    """Return the SpatialData element types to read when a dataset opens.

    Points and segmentations are read (lazily) so their keys can populate the tab
    lists; images are read separately (and defensively) so an image-less store
    still opens. The ``--skip-*`` flags gate whether layers are *rendered* at
    startup, not whether the metadata is read.
    """
    seg = "labels" if str(segmentation_source).lower() == "labels" else "shapes"
    return ("points", seg)


def _parse_version_or_none(value: str | None) -> Version | None:
    """Best-effort semantic version parsing."""
    if not value:
        return None
    try:
        return Version(str(value))
    except InvalidVersion:
        return None


def read_root_zarr_metadata(zarr_path: Path) -> dict | None:
    """Read root zarr metadata when present."""
    meta_path = Path(zarr_path) / "zarr.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text())
    except Exception:
        return None


def validate_spatialdata_store_compatibility(zarr_path: Path):
    """Fail early with an actionable message for incompatible SpatialData stores."""
    meta = read_root_zarr_metadata(zarr_path)
    if meta is None:
        return

    if meta.get("zarr_format") != 3:
        return

    attrs = meta.get("attributes", {})
    spatial_attrs = attrs.get("spatialdata_attrs", {})
    writer_version = spatial_attrs.get("spatialdata_software_version")

    installed_spatialdata = getattr(sd, "__version__", "unknown")
    installed_zarr = getattr(zarr, "__version__", "unknown")

    problems: list[str] = []
    zarr_version = _parse_version_or_none(installed_zarr)
    if zarr_version is not None and zarr_version.major < 3:
        problems.append(f"installed zarr is {installed_zarr} but this store is Zarr v3")

    writer_semver = _parse_version_or_none(writer_version)
    installed_semver = _parse_version_or_none(installed_spatialdata)
    if writer_semver is not None and installed_semver is not None and installed_semver < writer_semver:
        problems.append(
            f"store was written by spatialdata {writer_version} but this env has spatialdata {installed_spatialdata}"
        )

    if not problems:
        return

    details = "; ".join(problems)
    required_spatialdata = writer_version or "a version compatible with the store writer"
    raise RuntimeError(
        "Incompatible SpatialData reader environment for "
        f"{zarr_path}. {details}. "
        f"Update this viewer environment to spatialdata>={required_spatialdata} with zarr>=3."
    )


def memory_snapshot_gb() -> dict[str, float]:
    """Return current process/system memory snapshot in GB."""
    if psutil is None:
        return {"rss_gb": float("nan"), "sys_used_gb": float("nan")}

    proc = psutil.Process()
    rss = proc.memory_info().rss / (1024**3)
    used = psutil.virtual_memory().used / (1024**3)
    return {"rss_gb": float(rss), "sys_used_gb": float(used)}


def configure_napari_async_slicing(enabled: bool = True) -> bool:
    """Enable napari's cancellable background slicing for lazy raster layers.

    Multiscale image and outline viewport reads otherwise run on the Qt thread.
    napari's slicer cancels obsolete requests as the camera moves, which keeps
    pan/zoom events flowing even when the backing zarr still has work to do.
    """
    try:
        from napari.settings import get_settings

        get_settings().experimental.async_ = bool(enabled)
        return bool(get_settings().experimental.async_)
    except Exception as exc:
        log.warning("Could not configure napari asynchronous slicing (%s)", exc)
        return False


def is_registration_layer(layer) -> bool:
    """True for layers owned by the manual-registration controller."""
    metadata = getattr(layer, "metadata", None)
    return isinstance(metadata, Mapping) and LAYER_METADATA_KEY in metadata


def stable_layer_color(key: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Generate deterministic RGBA color for a layer key."""
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    hue = int(digest[:8], 16) / 0xFFFFFFFF
    sat = 0.75
    val = 0.95
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (float(r), float(g), float(b), float(alpha))


def segmentation_method(key: str) -> str:
    """Identify a segmentation, checking hybrid before the ProSeg prefix."""
    token = str(key).lower()
    for method in ("proseg_hybrid", "cellpose", "proseg"):
        if method in token:
            return method
    return token


def segmentation_color(key: str) -> tuple[float, float, float, float]:
    """Use the same segmentation outline colour on both platforms."""
    return {
        "cellpose": (0.0, 1.0, 0.0, 1.0),
        "proseg_hybrid": (1.0, 0.0, 1.0, 1.0),
        "proseg": (0.0, 1.0, 1.0, 1.0),
    }.get(segmentation_method(key), stable_layer_color(str(key)))


def image_colormap_for_channel(
    channel_name: str, fallback_index: int = 0, platform: str | None = None
) -> str:
    """Select a napari colormap based on channel name.

    The platform's explicit ``image_channel_colormaps`` win; otherwise the
    dapi / polyT / 18S / rna keyword rules apply, then a rotating fallback.
    """
    spec = find_platform_spec(platform)
    explicit = spec.channel_colormap(channel_name) if spec is not None else None
    if explicit is not None:
        return explicit
    name = str(channel_name).lower()
    if "dapi" in name:
        return "blue"
    if ("polyt" in name) or ("18s" in name) or ("rna" in name):
        return "green"

    fallback = ["gray", "magenta", "cyan", "yellow", "red", "orange"]
    return fallback[fallback_index % len(fallback)]


def contrast_limits_from_dtype(data) -> tuple[float, float] | None:
    """Return cheap contrast limits that avoid full-image min/max scans."""
    try:
        dtype = np.dtype(getattr(data, "dtype"))
    except Exception:
        return None

    if dtype.kind == "b":
        return (0.0, 1.0)
    if dtype.kind in ("u", "i"):
        info = np.iinfo(dtype)
        return (float(info.min), float(info.max))
    return None


def lazy_subsampled_pyramid(
    base_data,
    min_size: int = SYNTHETIC_IMAGE_PYRAMID_MIN_SIZE,
    max_levels: int = SYNTHETIC_IMAGE_PYRAMID_MAX_LEVELS,
) -> list[object]:
    """Build a lazy 2D pyramid by stride-subsampling a single-scale image."""
    levels = [base_data]
    data = base_data

    while len(levels) < max_levels and max(int(axis) for axis in data.shape) > min_size:
        if len(data.shape) != 2:
            break
        data = data[::2, ::2]
        if data.shape == levels[-1].shape:
            break
        levels.append(data)

    return levels


def lazy_coarsened_pyramid(
    base_data,
    step: int,
    reducer=None,
    min_size: int = SYNTHETIC_IMAGE_PYRAMID_MIN_SIZE,
    max_levels: int = SYNTHETIC_IMAGE_PYRAMID_MAX_LEVELS,
    tile: int = RASTER_DISPLAY_TILE_SIZE,
) -> list[object]:
    """Build materialized-ready coarse levels for an image or label array.

    Each level downsamples the trailing (y, x) axes by ``step`` using ``reducer``
    (``np.mean`` for intensity images; ``np.max`` for label ids so ids are
    preserved rather than averaged). Unlike stride subsampling, every returned
    level is a genuine reduced-resolution array, so reading a coarse tile does
    NOT force a full-resolution read once the level is persisted. Level 0 (the
    base) is intentionally excluded; callers reuse the existing lazy base array
    so the multi-gigapixel scale0 is never duplicated.
    """
    if da is None:
        return []
    if reducer is None:
        reducer = np.mean
    step = max(2, int(step))
    data = da.asarray(base_data)
    ndim = data.ndim
    if ndim not in (2, 3):
        return []
    y_axis, x_axis = ndim - 2, ndim - 1
    dtype = data.dtype
    is_integer = np.issubdtype(dtype, np.integer)

    levels: list[object] = []
    current = data
    prev_shape = tuple(int(s) for s in data.shape)
    while len(levels) < max_levels and max(int(current.shape[y_axis]), int(current.shape[x_axis])) > min_size:
        if int(current.shape[y_axis]) < step or int(current.shape[x_axis]) < step:
            break
        coarsened = da.coarsen(reducer, current, axes={y_axis: step, x_axis: step}, trim_excess=True)
        # Averaging promotes to float; round back for integer sources. Max/other
        # reducers preserve the integer dtype, so avoid a needless float round-trip.
        if reducer is np.mean and is_integer:
            coarsened = da.rint(coarsened).astype(dtype)
        else:
            coarsened = coarsened.astype(dtype)
        new_shape = tuple(int(s) for s in coarsened.shape)
        if new_shape[-2:] == prev_shape[-2:]:
            break
        if ndim == 3:
            chunks = (new_shape[0], min(tile, new_shape[1]), min(tile, new_shape[2]))
        else:
            chunks = (min(tile, new_shape[0]), min(tile, new_shape[1]))
        coarsened = coarsened.rechunk(chunks)
        levels.append(coarsened)
        current = coarsened
        prev_shape = new_shape
    return levels


def lazy_outline_pyramid(
    label_data,
    width: int,
    min_size: int = LABEL_OUTLINE_PYRAMID_MIN_SIZE,
    max_levels: int = LABEL_OUTLINE_PYRAMID_MAX_LEVELS,
) -> list[object]:
    """Build a coverage-preserving uint8 outline pyramid from a label image.

    Coarse levels average the finest outline instead of tracing a new opaque
    one-pixel boundary at every resolution. The resulting 0..255 values encode
    line coverage, preventing a coarse pixel from turning a sub-pixel boundary
    into a fully opaque block when napari switches multiscale levels.
    """
    width = max(1, int(width))
    base_outline = lazy_outline_mask(label_data, width=width)
    if da is not None:
        data = da.asarray(base_outline).astype(np.uint8) * np.uint8(OUTLINE_COVERAGE_MAX)
        levels: list[object] = [data]
        levels.extend(
            lazy_coarsened_pyramid(
                data,
                step=2,
                reducer=np.mean,
                min_size=min_size,
                max_levels=max(0, int(max_levels) - 1),
                tile=RASTER_DISPLAY_TILE_SIZE,
            )
        )
        return levels[: int(max_levels)]

    data = np.asarray(base_outline, dtype=np.uint8) * np.uint8(OUTLINE_COVERAGE_MAX)
    levels = [data]
    while len(levels) < int(max_levels) and max(int(axis) for axis in data.shape) > int(min_size):
        y = (data.shape[0] // 2) * 2
        x = (data.shape[1] // 2) * 2
        if y < 2 or x < 2:
            break
        reduced = data[:y, :x].reshape(y // 2, 2, x // 2, 2).mean(axis=(1, 3))
        data = np.rint(reduced).astype(np.uint8)
        if data.shape == levels[-1].shape:
            break
        levels.append(data)
    return levels


def lazy_label_pyramid(
    label_data,
    min_size: int = LABEL_OUTLINE_PYRAMID_MIN_SIZE,
    max_levels: int = LABEL_OUTLINE_PYRAMID_MAX_LEVELS,
) -> list[object]:
    """Build a lazy 2D label pyramid by max-pooling label ids."""
    if da is not None:
        data = da.asarray(label_data)
        levels: list[object] = [data]
        while len(levels) < max_levels and max(int(axis) for axis in data.shape) > min_size:
            data = da.coarsen(np.max, data, axes={0: 2, 1: 2}, trim_excess=True)
            if data.shape == levels[-1].shape:
                break
            levels.append(data)
        return levels

    data = np.asarray(label_data)
    levels = [data]
    while len(levels) < max_levels and max(int(axis) for axis in data.shape) > min_size:
        y = (data.shape[0] // 2) * 2
        x = (data.shape[1] // 2) * 2
        if y < 2 or x < 2:
            break
        data = data[:y, :x].reshape(y // 2, 2, x // 2, 2).max(axis=(1, 3))
        if data.shape == levels[-1].shape:
            break
        levels.append(data)
    return levels


def lazy_outline_mask(label_data, width: int) -> object:
    """Build one lazy uint8 outline mask from one 2D label level."""
    width = max(1, int(width))

    if da is not None:
        labels = da.asarray(label_data)
        return labels.map_overlap(
            label_outline_mask_chunk,
            depth=max(1, width),
            boundary=0,
            trim=True,
            dtype=np.uint8,
            width=width,
        )

    return label_outline_mask_chunk(label_data, width=width)


def complete_image_pyramid_for_display(
    scale_levels: list[tuple[str, xr.DataArray]],
    min_size: int = SYNTHETIC_IMAGE_PYRAMID_MIN_SIZE,
    max_levels: int = SYNTHETIC_IMAGE_PYRAMID_MAX_LEVELS,
) -> list[tuple[str, xr.DataArray]]:
    """Append lightweight overview levels when a stored image pyramid is shallow."""
    levels = list(scale_levels)
    if not levels or len(levels) >= int(max_levels) or da is None:
        return levels
    last = ensure_cyx(levels[-1][1])
    if max(int(axis) for axis in last.shape[-2:]) <= int(min_size):
        return levels
    arrays = lazy_coarsened_pyramid(
        last.data,
        step=2,
        reducer=np.mean,
        min_size=int(min_size),
        max_levels=int(max_levels) - len(levels),
        tile=RASTER_DISPLAY_TILE_SIZE,
    )
    channel_coords = None
    if "c" in last.coords:
        channel_coords = {"c": np.asarray(last.coords["c"].values)}
    for index, array in enumerate(arrays, start=len(levels)):
        levels.append(
            (
                f"runtime_overview_{index}",
                xr.DataArray(array, dims=("c", "y", "x"), coords=channel_coords),
            )
        )
    return levels[: int(max_levels)]


def rechunk_raster_levels_for_display(levels: list[object]) -> list[object]:
    """Bound 2D dask chunks so a small pan does not trigger large over-reads."""
    if da is None:
        return list(levels)
    tiled = []
    for level in levels:
        arr = da.asarray(level)
        chunks = tuple(
            min(RASTER_DISPLAY_TILE_SIZE, int(axis)) for axis in arr.shape
        )
        tiled.append(arr.rechunk(chunks))
    return tiled


def lazy_density_pyramid(
    density_cyx,
    min_size: int = SYNTHETIC_IMAGE_PYRAMID_MIN_SIZE,
    max_levels: int = SYNTHETIC_IMAGE_PYRAMID_MAX_LEVELS,
) -> list[object]:
    """Build a display pyramid with coarse levels normalized to base-bin density."""
    if da is None:
        data = np.asarray(density_cyx, dtype=np.float32)
        levels: list[object] = [data]
        while len(levels) < max_levels and max(int(axis) for axis in data.shape[-2:]) > min_size:
            y = (int(data.shape[1]) // 2) * 2
            x = (int(data.shape[2]) // 2) * 2
            if y < 2 or x < 2:
                break
            data = data[:, :y, :x].reshape(data.shape[0], y // 2, 2, x // 2, 2).mean(axis=(2, 4)).astype(
                np.float32,
                copy=False,
            )
            if data.shape == levels[-1].shape:
                break
            levels.append(data)
        return levels

    data = da.asarray(density_cyx).astype(np.float32)
    levels: list[object] = [data]
    while len(levels) < max_levels and max(int(axis) for axis in data.shape[-2:]) > min_size:
        axes = {axis: 2 for axis in (1, 2) if int(data.shape[axis]) >= 2}
        if len(axes) == 0:
            break
        data = da.coarsen(np.mean, data, axes=axes, trim_excess=True).astype(np.float32)
        if data.shape == levels[-1].shape:
            break
        levels.append(data)
    return levels


def rgba_array(color, alpha: float = 1.0) -> np.ndarray:
    """Convert common napari color inputs to an RGBA float array."""
    if isinstance(color, (list, tuple, np.ndarray)):
        arr = np.asarray(color, dtype=np.float32)
        if arr.size == 3:
            arr = np.concatenate([arr, np.asarray([1.0], dtype=np.float32)])
        if arr.size >= 4:
            arr = arr[:4].astype(np.float32, copy=False)
            arr[3] *= float(alpha)
            return arr

    text = str(color).strip().lower()
    named = {
        "black": (0.0, 0.0, 0.0),
        "white": (1.0, 1.0, 1.0),
        "red": (1.0, 0.0, 0.0),
        "green": (0.0, 1.0, 0.0),
        "blue": (0.0, 0.0, 1.0),
        "yellow": (1.0, 1.0, 0.0),
        "cyan": (0.0, 1.0, 1.0),
        "magenta": (1.0, 0.0, 1.0),
        "orange": (1.0, 0.55, 0.0),
    }
    if text in named:
        rgb = named[text]
        return np.asarray([rgb[0], rgb[1], rgb[2], float(alpha)], dtype=np.float32)

    if text.startswith("#"):
        raw = text[1:]
        if len(raw) == 3:
            raw = "".join(ch * 2 for ch in raw)
        if len(raw) == 6:
            rgb = tuple(int(raw[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
            return np.asarray([rgb[0], rgb[1], rgb[2], float(alpha)], dtype=np.float32)

    return np.asarray([1.0, 1.0, 1.0, float(alpha)], dtype=np.float32)


def outline_coverage_colormap(
    name: str,
    color,
    alpha: float = 1.0,
    gamma: float = OUTLINE_COVERAGE_GAMMA,
) -> Colormap:
    """Map outline coverage to a stable hue and compressed opacity.

    Interpolating from transparent black to the layer colour attenuates both
    RGB and alpha, making partially covered pixels effectively fade twice. Keep
    RGB fixed instead and apply a square-root alpha curve: ordinary one-pixel
    boundaries remain visible after a pyramid transition, while pixels holding
    several intersecting boundaries are only moderately brighter.
    """
    rgba = rgba_array(color, alpha=alpha)
    controls = np.linspace(0.0, 1.0, OUTLINE_COVERAGE_MAX + 1, dtype=np.float32)
    opacity = np.power(controls, max(float(gamma), np.finfo(np.float32).eps))
    colors = np.empty((controls.size, 4), dtype=np.float32)
    colors[:, :3] = rgba[:3]
    colors[:, 3] = rgba[3] * opacity
    return Colormap(
        colors,
        name=name,
        controls=controls,
    )


class PanelScrollArea(QScrollArea):
    """A control-panel tab's scroll area that keeps its content clear of the scrollbar.

    Where the style's scrollbars are transient (macOS), Qt lays the vertical
    scrollbar *over* the viewport's right edge instead of beside it, and with
    napari's stylesheet that bar stays drawn: the right ~13 px of every control
    (a spin box's "+", a combo's arrow) sat under it.  While the content
    scrolls vertically on such a style, reserve the bar's width as a right
    viewport margin, so the content lays out beside the bar as it does on
    styles without overlay scrollbars (where nothing changes).
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._overlay_margin = 0
        self.verticalScrollBar().rangeChanged.connect(lambda *_a: self._sync_overlay_margin())

    def overlay_scrollbars(self) -> bool:
        bar = self.verticalScrollBar()
        return bool(self.style().styleHint(QStyle.SH_ScrollBar_Transient, None, bar))

    def _sync_overlay_margin(self) -> None:
        bar = self.verticalScrollBar()
        scrolls = (
            self.verticalScrollBarPolicy() != Qt.ScrollBarAlwaysOff and bar.maximum() > bar.minimum()
        )
        want = 0
        if scrolls and self.overlay_scrollbars():
            want = max(bar.sizeHint().width(), bar.width() if bar.isVisible() else 0)
        if want != self._overlay_margin:
            self._overlay_margin = want
            self.setViewportMargins(0, 0, want, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_overlay_margin()


class FlowLayout(QLayout):
    """A layout that lays widgets left-to-right and wraps to new rows as needed.

    Used for the tab buttons so every button keeps its full-text width (nothing is
    elided) and the row simply wraps onto additional rows when the dock is narrow.
    Adapted from the canonical Qt FlowLayout example.
    """

    def __init__(self, parent=None, margin: int = 0, hspacing: int = 4, vspacing: int = 4):
        super().__init__(parent)
        self._items: list = []
        self._hspace = hspacing
        self._vspace = vspacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item):  # noqa: N802 (Qt override)
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect):  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect, test_only: bool) -> int:
        margins = self.contentsMargins()
        x = rect.x() + margins.left()
        y = rect.y() + margins.top()
        right = rect.right() - margins.right()
        line_height = 0
        for item in self._items:
            hint = item.sizeHint()
            w, h = hint.width(), hint.height()
            next_x = x + w + self._hspace
            if next_x - self._hspace > right and line_height > 0:
                x = rect.x() + margins.left()
                y = y + line_height + self._vspace
                next_x = x + w + self._hspace
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), QSize(w, h)))
            x = next_x
            line_height = max(line_height, h)
        return y + line_height - rect.y() + margins.bottom()


class ResponsiveTabStack(QStackedWidget):
    """Hidden tabs must not impose their minimum size on the entire window."""

    def minimumSizeHint(self):
        return QSize(120, 0)

    def sizeHint(self):
        current = self.currentWidget()
        return current.sizeHint() if current is not None else QSize(300, 400)


class _WrappingFormBox(QWidget):
    """A widget whose QFormLayout puts every label above its field when the
    widest label plus the widest field's minimum does not fit beside it.

    QFormLayout.WrapLongRows decides row by row and, with napari's stylesheet,
    can keep a row side by side while squeezing its field below its minimum
    (the field then runs past the box's right edge).  Wrapping all rows or
    none is decided here from the current size hints on every resize.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._form = None

    def set_form(self, form) -> None:
        self._form = form
        self._update_wrap(self.width())

    def _side_by_side_width(self) -> int:
        form = self._form
        widest_label = widest_field = 0
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.LabelRole)
            field = form.itemAt(row, QFormLayout.FieldRole)
            if label is not None and label.widget() is not None:
                widest_label = max(widest_label, label.widget().sizeHint().width())
            if field is not None and field.widget() is not None:
                widget = field.widget()
                widest_field = max(widest_field, widget.minimumSizeHint().width(), widget.minimumWidth())
        margins = form.contentsMargins()
        return widest_label + max(form.horizontalSpacing(), 0) + widest_field + margins.left() + margins.right()

    def _update_wrap(self, width: int) -> None:
        if self._form is None:
            return
        policy = QFormLayout.DontWrapRows if width >= self._side_by_side_width() else QFormLayout.WrapAllRows
        if self._form.rowWrapPolicy() != policy:
            self._form.setRowWrapPolicy(policy)

    def resizeEvent(self, event):  # noqa: N802 (Qt override)
        self._update_wrap(event.size().width())
        super().resizeEvent(event)

    def changeEvent(self, event):  # noqa: N802 (Qt override)
        if event.type() in (QEvent.StyleChange, QEvent.FontChange):
            self._update_wrap(self.width())
        super().changeEvent(event)


class ViewerControlPanel(QWidget):
    """Right-dock control panel: tabbed controls with a shared progress bar.

    Tabs (a wrapping button bar across the top): Gene inspector, Cell segmentation, Cell type labels,
    Per cell statistics, Draw tissue annotations, Images, Dataset, UMAP, Cell groups, Zarr metadata, and
    Manual registration and HITL seg crops.
    A progress bar (determinate while a stage reports counts, else busy) plus a stage label sit
    below the tabs and stay visible whatever tab is selected.
    """

    # Thread-safe status/progress updates: heavy work runs in napari
    # thread_workers that call these from a background thread. Routing every
    # update through a Qt signal marshals the actual widget mutation back onto
    # the GUI thread.
    status_message = Signal(str)
    progress_message = Signal(str, str, bool)  # (stage key, text, active)
    # (stage key, done, total, phase text, unit); object carries counts > 2**31.
    progress_value = Signal(str, object, object, str, str)
    dataset_open_requested = Signal()

    def __init__(
        self,
        datasets: list[str],
        gene_inspector_widget,
        cell_type_widget,
        load_callback,
        load_selected_labels_callback,
        unload_selected_shapes_callback,
        load_transcripts_callback,
        unload_transcripts_callback,
        load_selected_image_callback,
        load_all_images_callback,
        unload_selected_image_callback,
        load_cellpose_values_callback,
        remove_cellpose_values_callback,
        create_annotation_layers_callback,
        set_annotation_piece_callback,
        apply_annotation_piece_callback,
        snap_annotation_side_edges_callback,
        validate_annotation_callback,
        export_annotation_callback,
        create_object_annotation_callback,
        validate_object_annotations_callback,
        export_object_annotations_callback,
        load_object_annotations_callback,
        load_paired_callback,
        load_standalone_callback,
        initial_dataset: str | None = None,
        expand_layer_controls_callback=None,
        settings: QSettings | None = None,
        switch_paired_view_callback=None,
        umap_widget=None,
        load_registration_callback=None,
        registration_widget=None,
        standalone_platform_callback=None,
        cell_group_widget=None,
        hitl_crop_widget=None,
        load_annotations_callback=None,
        find_atlas_file_callback=None,
        show_atlas_regions_callback=None,
        annotation_pieces_callback=None,
    ):
        super().__init__()
        self._annotation_pieces_callback = annotation_pieces_callback
        self._load_annotations_callback = load_annotations_callback
        self._find_atlas_file_callback = find_atlas_file_callback
        self._show_atlas_regions_callback = show_atlas_regions_callback
        # Returns the effective platform of the last standalone load (the controller
        # re-labels a store on authoritative detection); recents record that one.
        self._standalone_platform_callback = standalone_platform_callback
        self._gene_inspector_widget = gene_inspector_widget
        self._cell_type_widget = cell_type_widget
        self._umap_widget = umap_widget
        self._load_registration_callback = load_registration_callback
        self._registration_widget = registration_widget
        self._registration_active = False
        self._registration_tab_index: int | None = None
        self._cell_group_widget = cell_group_widget
        self._hitl_crop_widget = hitl_crop_widget
        self.spatialdata_explorer = SpatialDataExplorerWidget()
        self._load_callback = load_callback
        self._load_selected_labels_callback = load_selected_labels_callback
        self._unload_selected_shapes_callback = unload_selected_shapes_callback
        self._load_transcripts_callback = load_transcripts_callback
        self._unload_transcripts_callback = unload_transcripts_callback
        self._load_selected_image_callback = load_selected_image_callback
        self._load_all_images_callback = load_all_images_callback
        self._unload_selected_image_callback = unload_selected_image_callback
        self._load_paired_callback = load_paired_callback
        self._load_standalone_callback = load_standalone_callback
        self._switch_paired_view_callback = switch_paired_view_callback
        self._expand_layer_controls_callback = expand_layer_controls_callback
        self._settings = settings or QSettings(
            "Napari Compare Xenium MERSCOPE",
            "Spatialomics Viewer",
        )
        self._load_cellpose_values_callback = load_cellpose_values_callback
        self._remove_cellpose_values_callback = remove_cellpose_values_callback
        self._create_annotation_layers_callback = create_annotation_layers_callback
        self._set_annotation_piece_callback = set_annotation_piece_callback
        self._apply_annotation_piece_callback = apply_annotation_piece_callback
        self._snap_annotation_side_edges_callback = snap_annotation_side_edges_callback
        self._validate_annotation_callback = validate_annotation_callback
        self._export_annotation_callback = export_annotation_callback
        self._create_object_annotation_callback = create_object_annotation_callback
        self._validate_object_annotations_callback = validate_object_annotations_callback
        self._export_object_annotations_callback = export_object_annotations_callback
        self._load_object_annotations_callback = load_object_annotations_callback

        self._progress_display = ProgressDisplay()
        self._active_stages: dict[str, str] = self._progress_display.stages
        self._loaded_shape_keys: set[str] = set()
        self._loaded_image_entries: set[tuple[str, str]] = set()
        self._LOADED_TEXT_COLOR = QColor(0x3E, 0xCF, 0x6B)  # green for loaded rows

        # -- Dataset loader (its own tab) -----------------------------------
        self._dataset_combo = QComboBox()
        self._dataset_combo.addItems(datasets)
        if initial_dataset in datasets:
            self._dataset_combo.setCurrentText(initial_dataset)
        self._dataset_combo.currentTextChanged.connect(self._on_dataset_changed)
        self._reload_button = QPushButton("Reload Dataset")
        self._reload_button.setEnabled(bool(datasets))
        self._reload_button.clicked.connect(self._on_reload_clicked)
        self._load_paired_side_button = QPushButton(
            "Load new paired dataset side-by-side"
        )
        self._load_paired_side_button.clicked.connect(
            lambda _checked=False: self._on_load_paired(ViewMode.SIDE_BY_SIDE)
        )
        self._load_paired_overlay_button = QPushButton(
            "Load new paired dataset stacked overlay"
        )
        self._load_paired_overlay_button.clicked.connect(
            lambda _checked=False: self._on_load_paired(ViewMode.STACKED_OVERLAY)
        )
        # Compatibility alias used by the empty-view welcome arrow.
        self._load_paired_button = self._load_paired_side_button
        self._switch_side_by_side_button = QPushButton(
            "Switch to side-by-side view"
        )
        self._switch_side_by_side_button.clicked.connect(
            lambda _checked=False: self._on_switch_paired_view(
                ViewMode.SIDE_BY_SIDE
            )
        )
        self._switch_stacked_overlay_button = QPushButton(
            "Switch to Stacked overlay view"
        )
        self._switch_stacked_overlay_button.clicked.connect(
            lambda _checked=False: self._on_switch_paired_view(
                ViewMode.STACKED_OVERLAY
            )
        )
        # One loader button per standalone platform, in registry order.
        self._load_standalone_buttons: dict[str, QPushButton] = {}
        for standalone_platform in standalone_platforms():
            button = QPushButton(
                f"Load new standalone {platform_display_name(standalone_platform)} dataset"
            )
            button.clicked.connect(
                lambda _checked=False, name=standalone_platform: self._on_load_standalone(name)
            )
            self._load_standalone_buttons[standalone_platform] = button
        self._load_standalone_merscope_button = self._load_standalone_buttons[MERSCOPE]
        self._load_standalone_xenium_button = self._load_standalone_buttons[XENIUM]
        self._load_standalone_atera_button = self._load_standalone_buttons[ATERA]
        self._load_registration_button = QPushButton("Load image data")
        self._load_registration_button.setToolTip(
            "Open a MerXen manual-registration store: <id>_prepared.zarr to place landmarks, "
            "or <run_id>_registered.zarr to inspect a registration result."
        )
        self._load_registration_button.setEnabled(load_registration_callback is not None)
        self._load_registration_button.clicked.connect(self._on_load_registration)
        self._recent_dataset_list = QListWidget()
        self._recent_dataset_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self._recent_dataset_list.setMaximumHeight(220)
        self._recent_dataset_list.itemActivated.connect(self._on_recent_dataset_activated)
        self._recent_dataset_list.currentItemChanged.connect(
            self._on_recent_dataset_selection_changed
        )
        self._open_recent_dataset_button = QPushButton("Open selected recent dataset")
        self._open_recent_dataset_button.setEnabled(False)
        self._open_recent_dataset_button.clicked.connect(self._on_open_recent_dataset)
        self._recent_datasets = self._read_recent_datasets()
        self._refresh_recent_dataset_list()

        # -- Cell segmentation ----------------------------------------------
        self._shape_list = QListWidget()
        self._shape_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._shape_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._load_selected_labels_button = QPushButton("Load selected cell segmentation")
        self._load_selected_labels_button.clicked.connect(self._on_load_selected_labels)
        self._unload_selected_shapes_button = QPushButton("Unload selected cell segmentation")
        self._unload_selected_shapes_button.clicked.connect(self._on_unload_selected_shapes)

        # -- Per cell statistics --------------------------------------------
        self._cellpose_channel_combo = QComboBox()
        self._cellpose_statistic_combo = QComboBox()
        self._cellpose_colormap_combo = QComboBox()
        self._cellpose_colormap_combo.addItems(["viridis", "magma", "inferno", "plasma", "turbo", "gray"])
        self._load_cellpose_values_button = QPushButton("Load per-cell statistic overlay")
        self._load_cellpose_values_button.clicked.connect(self._on_load_cellpose_values)
        self._remove_cellpose_values_button = QPushButton("Unload per-cell statistic overlay")
        self._remove_cellpose_values_button.clicked.connect(self._on_remove_cellpose_values)
        self.set_cellpose_value_options([], [], enabled=False)

        # -- Transcripts (Gene inspector tab) -------------------------------
        self._load_transcripts_button = QPushButton("Load transcripts")
        self._load_transcripts_button.setToolTip("Load or reload transcripts and rebuild the gene panel.")
        self._load_transcripts_button.clicked.connect(self._on_load_transcripts)
        self._unload_transcripts_button = QPushButton("Unload transcripts")
        self._unload_transcripts_button.clicked.connect(self._on_unload_transcripts)

        # -- Images ----------------------------------------------------------
        self._image_list = QListWidget()
        self._image_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._image_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._load_selected_image_button = QPushButton("Load selected image(s)")
        self._load_selected_image_button.clicked.connect(self._on_load_selected_image)
        self._load_all_images_button = QPushButton("Load all images")
        self._load_all_images_button.clicked.connect(self._on_load_all_images)
        self._unload_selected_image_button = QPushButton("Unload selected image(s)")
        self._unload_selected_image_button.clicked.connect(self._on_unload_selected_image)

        # -- Draw tissue annotations (cortical depth) -----------------------
        self._create_annotations_button = QPushButton("Create Drawing Layers")
        self._create_annotations_button.clicked.connect(self._on_create_annotations)
        self._piece_combo = QComboBox()
        self._piece_combo.setEditable(True)
        self._piece_combo.addItem(CORTICAL_DEPTH_DEFAULT_PIECE_ID)
        self._piece_combo.currentTextChanged.connect(self._on_piece_changed)
        self._new_piece_button = QPushButton("New Piece")
        self._new_piece_button.clicked.connect(self._on_new_piece)
        self._apply_piece_button = QPushButton("Apply Piece To Selection")
        self._apply_piece_button.clicked.connect(self._on_apply_piece)
        self._snap_side_edges_button = QPushButton("Snap Boundaries To Edge")
        self._snap_side_edges_button.clicked.connect(self._on_snap_side_edges)
        self._validate_annotations_button = QPushButton("Validate Annotations")
        self._validate_annotations_button.clicked.connect(self._on_validate_annotations)
        self._export_annotations_button = QPushButton("Export Combined GeoJSON")
        self._export_annotations_button.clicked.connect(self._on_export_annotations)
        self._object_name_input = QLineEdit()
        self._object_name_input.setPlaceholderText("e.g. Amyloid plaques")
        self._load_annotations_button = QPushButton("Load Pia/WM Lines")
        self._load_annotations_button.setToolTip(ATLAS_LINES_TOOLTIP)
        self._load_annotations_button.clicked.connect(self._on_load_annotations)
        self._atlas_level_combo = QComboBox()
        self._atlas_level_combo.addItems(list(ATLAS_REGION_LEVELS))
        self._show_atlas_regions_button = QPushButton("Show Region Borders")
        self._show_atlas_regions_button.setToolTip(ATLAS_REGIONS_TOOLTIP)
        self._show_atlas_regions_button.clicked.connect(self._on_show_atlas_regions)
        self._create_object_annotations_button = QPushButton("Create Named Object Layer")
        self._create_object_annotations_button.clicked.connect(
            self._on_create_object_annotations
        )
        self._validate_object_annotations_button = QPushButton(
            "Validate Object Annotations"
        )
        self._validate_object_annotations_button.clicked.connect(
            self._on_validate_object_annotations
        )
        self._export_object_annotations_button = QPushButton("Export Object GeoJSON")
        self._export_object_annotations_button.clicked.connect(
            self._on_export_object_annotations
        )
        self._load_object_annotations_button = QPushButton("Load Object GeoJSON")
        self._load_object_annotations_button.clicked.connect(
            self._on_load_object_annotations
        )
        self.set_paired_view_mode(None)

        # -- Progress + status (shared, below the tabs) ---------------------
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)  # indeterminate "busy" animation
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        self._progress_label = QLabel("")
        self._progress_label.setWordWrap(True)
        self._status_label = QLabel("Ready")
        self._status_label.setWordWrap(True)
        self.status_message.connect(self._on_status_message)
        self.progress_message.connect(self._on_progress_message)
        self.progress_value.connect(self._on_progress_value)

        # -- Assemble tabs ---------------------------------------------------
        # A wrapping button bar (each button keeps its full-text width and wraps
        # onto extra rows on narrow docks) drives a QStackedWidget, so tab names
        # are never truncated regardless of dock width.
        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)
        self._tab_bar = QWidget()
        self._tab_bar_layout = FlowLayout(self._tab_bar, margin=0, hspacing=4, vspacing=4)
        _tab_bar_policy = self._tab_bar.sizePolicy()
        _tab_bar_policy.setHeightForWidth(True)
        _tab_bar_policy.setVerticalPolicy(QSizePolicy.Minimum)
        self._tab_bar.setSizePolicy(_tab_bar_policy)
        self._tab_stack = ResponsiveTabStack()
        tabs = (
            ("Gene inspector", self._build_genes_tab),
            ("Cell segmentation", self._build_segmentation_tab),
            ("Cell type labels", self._build_cell_type_tab),
            ("Per cell statistics", self._build_statistics_tab),
            ("Draw tissue annotations", self._build_annotations_tab),
            ("Images", self._build_images_tab),
            ("Dataset loader", self._build_dataset_tab),
            ("UMAP", self._build_umap_tab),
            ("Cell groups", self._build_cell_groups_tab),
            ("Zarr metadata", lambda: self.spatialdata_explorer),
            ("Manual registration", self._build_registration_tab),
            ("HITL seg crops", self._build_hitl_crops_tab),
        )
        for title, builder in tabs:
            self._add_tab(title, builder())
        tab_titles = [title for title, _builder in tabs]
        self._registration_tab_index = tab_titles.index("Manual registration")
        initial_tab_index = 0 if datasets else tab_titles.index("Dataset loader")
        initial_tab_button = self._tab_group.button(initial_tab_index)
        if initial_tab_button is not None:
            initial_tab_button.setChecked(True)
            self._tab_stack.setCurrentIndex(initial_tab_index)

        outer = QVBoxLayout()
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)
        outer.addWidget(self._tab_bar)
        outer.addWidget(self._tab_stack, stretch=1)
        outer.addWidget(self._progress_bar)
        outer.addWidget(self._progress_label)
        outer.addWidget(self._status_label)
        self.setLayout(outer)
        self.setMinimumWidth(240)

    #: White background + black bold text so the tabs read as the main controls
    #: on napari's dark theme; the checked tab gets a blue border/underline.
    _TAB_BUTTON_STYLE = (
        "QPushButton {"
        " background: #ffffff; color: #000000; font-weight: bold;"
        " border: 1px solid #b0b0b0; border-radius: 4px; padding: 3px 8px; }"
        "QPushButton:hover { background: #eef2f7; }"
        "QPushButton:checked {"
        " background: #ffffff; color: #000000;"
        " border: 2px solid #1a73e8; border-bottom: 3px solid #1a73e8; }"
    )

    def _add_tab(self, title: str, widget: QWidget):
        """Add a wrapping tab button + its page to the stacked widget."""
        index = self._tab_stack.addWidget(widget)
        button = QPushButton(title)
        button.setCheckable(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setStyleSheet(self._TAB_BUTTON_STYLE)
        button.clicked.connect(lambda _checked=False, idx=index: self._tab_stack.setCurrentIndex(idx))
        if title in {"Draw tissue annotations", "HITL seg crops"} and self._expand_layer_controls_callback is not None:
            button.clicked.connect(
                lambda _checked=False: self._expand_layer_controls_callback()
            )
        self._tab_group.addButton(button, index)
        self._tab_bar_layout.addWidget(button)

    # -- tab builders -------------------------------------------------------
    def _scrollable(self, layout) -> QScrollArea:
        content = QWidget()
        content.setLayout(layout)
        scroll = PanelScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _build_genes_tab(self) -> QWidget:
        layout = QVBoxLayout()
        # No side margins: the inspector brings its own, and every pixel counts
        # once the vertical scrollbar takes its share of a narrow dock.
        layout.setContentsMargins(0, 6, 0, 6)
        layout.setSpacing(6)
        # The load/unload buttons wrap onto two rows on a narrow dock instead of
        # forcing the tab wider than the panel (side by side they need ~370 px).
        self._transcript_buttons_row = QWidget()
        row = FlowLayout(self._transcript_buttons_row, margin=0, hspacing=6, vspacing=6)
        # Lined up with the inspector's contents; short button captions fit
        # beside the scrollbar across native and napari styles.
        side = GeneInspectorWidget.SIDE_MARGIN
        row.setContentsMargins(side, 0, side, 0)
        row.addWidget(self._load_transcripts_button)
        row.addWidget(self._unload_transcripts_button)
        row_policy = self._transcript_buttons_row.sizePolicy()
        row_policy.setHeightForWidth(True)
        row_policy.setVerticalPolicy(QSizePolicy.Minimum)
        self._transcript_buttons_row.setSizePolicy(row_policy)
        layout.addWidget(self._transcript_buttons_row)
        # The gene inspector widget provides the per-gene list + spot controls.
        if self._gene_inspector_widget is not None:
            layout.addWidget(self._gene_inspector_widget, stretch=1)
        else:
            layout.addStretch(1)
        # Scrollable like the other tabs: in a short window the inspector keeps
        # every control at its minimum height (and scrolls) instead of being
        # squashed until rows overlap.  Its width follows the dock: the
        # inspector's minimum width fits the viewport of the narrowest panel
        # even with the vertical scrollbar showing, and the content keeps that
        # minimum (a horizontal scrollbar, never a silent clip, if a dock is
        # ever narrower still).
        return self._scrollable(layout)

    def _build_cell_type_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        # The cell-type widget provides the segmentation/level controls, the
        # opacity slider, and the per-type tick list.
        if self._cell_type_widget is not None:
            layout.addWidget(self._cell_type_widget, stretch=1)
        else:
            layout.addStretch(1)
        tab = QWidget()
        tab.setLayout(layout)
        return tab

    def _build_umap_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        # The UMAP widget holds the open-window toggle plus source/colour controls;
        # the scatter itself lives in a separate floating window.
        if self._umap_widget is not None:
            layout.addWidget(self._umap_widget)
        else:
            layout.addWidget(QLabel("UMAP view unavailable."))
        layout.addStretch(1)
        return self._scrollable(layout)

    def _build_cell_groups_tab(self) -> QWidget:
        if self._cell_group_widget is not None:
            return self._cell_group_widget
        return QLabel("Cell groups unavailable.")

    def _build_hitl_crops_tab(self) -> QWidget:
        if self._hitl_crop_widget is not None:
            layout = QVBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self._hitl_crop_widget)
            return self._scrollable(layout)
        return QLabel("Open a standalone dataset to choose HITL crops.")

    def _build_segmentation_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Cell segmentations"))
        layout.addWidget(self._shape_list, stretch=1)
        layout.addWidget(self._load_selected_labels_button)
        layout.addWidget(self._unload_selected_shapes_button)
        tab = QWidget()
        tab.setLayout(layout)
        return tab

    def _build_statistics_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Per-cell statistics overlay"))
        layout.addWidget(QLabel("Channel"))
        layout.addWidget(self._cellpose_channel_combo)
        layout.addWidget(QLabel("Statistic"))
        layout.addWidget(self._cellpose_statistic_combo)
        layout.addWidget(QLabel("Colormap"))
        layout.addWidget(self._cellpose_colormap_combo)
        layout.addWidget(self._load_cellpose_values_button)
        layout.addWidget(self._remove_cellpose_values_button)
        layout.addStretch(1)
        return self._scrollable(layout)

    def _build_annotations_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Allen CCF Regions"))
        atlas_row = QHBoxLayout()
        atlas_row.addWidget(self._atlas_level_combo)
        atlas_row.addWidget(self._show_atlas_regions_button)
        layout.addLayout(atlas_row)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Cortical Depth Annotations"))
        layout.addWidget(self._create_annotations_button)
        layout.addWidget(self._load_annotations_button)
        layout.addWidget(QLabel("Current Tissue Piece"))
        layout.addWidget(self._piece_combo)
        piece_row = QHBoxLayout()
        piece_row.addWidget(self._new_piece_button)
        piece_row.addWidget(self._apply_piece_button)
        layout.addLayout(piece_row)
        layout.addWidget(self._snap_side_edges_button)
        layout.addWidget(self._validate_annotations_button)
        layout.addWidget(self._export_annotations_button)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Distance-from-object Annotations"))
        layout.addWidget(QLabel("Object Set Name"))
        layout.addWidget(self._object_name_input)
        layout.addWidget(self._create_object_annotations_button)
        layout.addWidget(self._validate_object_annotations_button)
        layout.addWidget(self._export_object_annotations_button)
        layout.addWidget(self._load_object_annotations_button)
        layout.addStretch(1)
        return self._scrollable(layout)

    def _build_images_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Image channels"))
        layout.addWidget(self._image_list, stretch=1)
        layout.addWidget(self._load_selected_image_button)
        layout.addWidget(self._load_all_images_button)
        layout.addWidget(self._unload_selected_image_button)
        tab = QWidget()
        tab.setLayout(layout)
        return tab

    def _build_dataset_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Current dataset"))
        layout.addWidget(self._dataset_combo)
        layout.addWidget(self._reload_button)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)
        layout.addWidget(QLabel("Open a different dataset"))
        layout.addWidget(self._load_paired_side_button)
        layout.addWidget(self._load_paired_overlay_button)
        for button in self._load_standalone_buttons.values():
            layout.addWidget(button)
        layout.addSpacing(10)
        layout.addWidget(QLabel("Paired dataset layout"))
        layout.addWidget(self._switch_side_by_side_button)
        layout.addWidget(self._switch_stacked_overlay_button)
        layout.addSpacing(10)
        layout.addWidget(QLabel("Manual Registration"))
        layout.addWidget(self._load_registration_button)
        layout.addSpacing(10)
        layout.addWidget(QLabel("Recently viewed"))
        layout.addWidget(self._recent_dataset_list)
        layout.addWidget(self._open_recent_dataset_button)
        layout.addStretch(1)
        return self._scrollable(layout)

    def _build_registration_tab(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self._registration_hint = QLabel(
            "No manual-registration store is open. Use Dataset loader ▸ Manual Registration "
            "▸ Load image data."
        )
        self._registration_hint.setWordWrap(True)
        layout.addWidget(self._registration_hint)
        if self._registration_widget is not None:
            self._registration_widget.setEnabled(False)
            layout.addWidget(self._registration_widget, stretch=1)
        else:
            layout.addWidget(QLabel("Manual registration is unavailable in this build."))
        return self._scrollable(layout)

    # -- public API ---------------------------------------------------------
    @property
    def current_dataset(self) -> str:
        return str(self._dataset_combo.currentText())

    def set_status(self, text: str):
        # Safe to call from any thread; the queued signal hops to the GUI thread.
        self.status_message.emit(str(text))

    def set_progress(self, key: str, text: str, active: bool):
        # Safe to call from any thread; the queued signal hops to the GUI thread.
        self.progress_message.emit(str(key), str(text), bool(active))

    def _on_status_message(self, text: str):
        self._status_label.setText(str(text))

    def set_progress_value(self, key: str, done: int, total: int, text: str = "", unit: str = ""):
        """Determinate count for an active stage. Safe to call from any thread."""
        self.progress_value.emit(str(key), int(done), int(total), str(text or ""), str(unit or ""))

    def _on_progress_message(self, key: str, text: str, active: bool):
        self._progress_display.set_stage(str(key), str(text), bool(active))
        self._refresh_progress()

    def _on_progress_value(self, key: str, done, total, text: str, unit: str):
        if self._progress_display.set_value(str(key), int(done), int(total), str(text), str(unit)):
            self._refresh_progress()

    def _refresh_progress(self):
        """Draw the combined stages: determinate when a stage has a count, else busy."""
        display = self._progress_display
        if not display.active:
            self._progress_bar.setVisible(False)
            self._progress_bar.setRange(0, 0)
            self._progress_label.setText("")
            return
        minimum, maximum, value = display.bar()
        bar = self._progress_bar
        if (bar.minimum(), bar.maximum()) != (minimum, maximum):
            bar.setRange(minimum, maximum)
        if maximum > 0:
            bar.setValue(value)
        bar.setTextVisible(maximum > 0)
        bar.setVisible(True)
        self._progress_label.setText(display.label())

    def set_shape_keys(self, keys: list[str]):
        self._shape_list.clear()
        for key in keys:
            self._shape_list.addItem(QListWidgetItem(str(key)))
        self._apply_shape_key_colors()

    def set_loaded_shape_keys(self, keys: list[str]):
        """Recolor the segmentations that currently have a loaded layer (green)."""
        self._loaded_shape_keys = {str(k) for k in keys}
        self._apply_shape_key_colors()

    def _apply_shape_key_colors(self):
        for i in range(self._shape_list.count()):
            item = self._shape_list.item(i)
            if str(item.text()) in self._loaded_shape_keys:
                item.setForeground(self._LOADED_TEXT_COLOR)
            else:
                item.setData(Qt.ForegroundRole, None)  # reset to the theme default

    def set_image_entries(self, entries: list[tuple[str, str, str]]):
        """Populate the image list, one row per (image, channel).

        ``entries`` is a list of ``(display_label, image_key, channel)``. The
        image_key/channel pair is stashed on the item so selections map back to
        the exact channel layer.
        """
        self._image_list.clear()
        for label, image_key, channel in entries:
            item = QListWidgetItem(str(label))
            item.setData(Qt.UserRole, (str(image_key), str(channel)))
            self._image_list.addItem(item)
        self._apply_image_entry_colors()

    def set_loaded_image_entries(self, entries):
        """Recolor the image channels that currently have a loaded layer (green)."""
        self._loaded_image_entries = {(str(k), str(c)) for k, c in entries}
        self._apply_image_entry_colors()

    def _apply_image_entry_colors(self):
        for i in range(self._image_list.count()):
            item = self._image_list.item(i)
            data = item.data(Qt.UserRole)
            key = (str(data[0]), str(data[1])) if data else None
            if key in self._loaded_image_entries:
                item.setForeground(self._LOADED_TEXT_COLOR)
            else:
                item.setData(Qt.ForegroundRole, None)  # reset to the theme default

    def set_cellpose_value_options(self, channels: list[str], statistics: list[str], enabled: bool):
        channel_current = str(self._cellpose_channel_combo.currentText())
        statistic_current = str(self._cellpose_statistic_combo.currentText())

        self._cellpose_channel_combo.clear()
        self._cellpose_statistic_combo.clear()
        self._cellpose_channel_combo.addItems([str(value) for value in channels])
        self._cellpose_statistic_combo.addItems([str(value) for value in statistics])

        if channel_current in channels:
            self._cellpose_channel_combo.setCurrentText(channel_current)
        elif "DAPI" in channels:
            self._cellpose_channel_combo.setCurrentText("DAPI")

        if statistic_current in statistics:
            self._cellpose_statistic_combo.setCurrentText(statistic_current)
        elif "median" in statistics:
            self._cellpose_statistic_combo.setCurrentText("median")

        enabled = bool(enabled) and len(channels) > 0 and len(statistics) > 0
        for widget in (
            self._cellpose_channel_combo,
            self._cellpose_statistic_combo,
            self._cellpose_colormap_combo,
            self._load_cellpose_values_button,
            self._remove_cellpose_values_button,
        ):
            widget.setEnabled(enabled)

    def selected_shape_keys(self) -> list[str]:
        return [str(item.text()) for item in self._shape_list.selectedItems()]

    def selected_image_entries(self) -> list[tuple[str, str]]:
        entries: list[tuple[str, str]] = []
        for item in self._image_list.selectedItems():
            data = item.data(Qt.UserRole)
            if data:
                entries.append((str(data[0]), str(data[1])))
        return entries

    def current_annotation_piece(self) -> str:
        text = str(self._piece_combo.currentText()).strip()
        return text or CORTICAL_DEPTH_DEFAULT_PIECE_ID

    def set_datasets(self, names: list[str], initial: str | None = None):
        """Repopulate the current-dataset dropdown after loading new stores."""
        self._dataset_combo.blockSignals(True)
        try:
            self._dataset_combo.clear()
            self._dataset_combo.addItems([str(n) for n in names])
            if initial and initial in names:
                self._dataset_combo.setCurrentText(str(initial))
        finally:
            self._dataset_combo.blockSignals(False)
        self._reload_button.setEnabled(bool(names))

    def _cortical_depth_tools(self) -> tuple:
        return (
            self._create_annotations_button,
            self._load_annotations_button,
            self._atlas_level_combo,
            self._show_atlas_regions_button,
            self._new_piece_button,
            self._apply_piece_button,
            self._snap_side_edges_button,
            self._validate_annotations_button,
            self._export_annotations_button,
        )

    def _object_annotation_tools(self) -> tuple:
        return (
            self._create_object_annotations_button,
            self._validate_object_annotations_button,
            self._export_object_annotations_button,
            self._load_object_annotations_button,
        )

    def set_dataset_capabilities(
        self,
        *,
        cortical_depth: bool = True,
        object_annotations: bool = True,
        cortical_depth_reason: str = "",
        object_annotations_reason: str = "",
    ) -> None:
        """Enable the annotation tools only for platforms that support them.

        A disabled tool carries the reason as its tooltip. Paired and
        registration modes still disable them on top of this.
        """
        self._supports_cortical_depth = bool(cortical_depth)
        self._supports_object_annotations = bool(object_annotations)
        for widgets, supported, reason in (
            (self._cortical_depth_tools(), self._supports_cortical_depth, cortical_depth_reason),
            (self._object_annotation_tools(), self._supports_object_annotations, object_annotations_reason),
        ):
            for widget in widgets:
                widget.setToolTip("" if supported else str(reason))
        if getattr(self, "_registration_active", False):
            return
        self.set_paired_view_mode(getattr(self, "_paired_view_mode", None))

    def set_paired_view_mode(self, mode: ViewMode | str | None):
        """Update dataset controls for standalone or simultaneous paired viewing."""
        paired_mode = None if mode is None else ViewMode.coerce(mode)
        self._paired_view_mode = paired_mode
        paired = paired_mode is not None
        self._dataset_combo.setEnabled(not paired)
        self._reload_button.setEnabled(not paired and self._dataset_combo.count() > 0)
        self._switch_side_by_side_button.setEnabled(
            paired and paired_mode is not ViewMode.SIDE_BY_SIDE
        )
        self._switch_stacked_overlay_button.setEnabled(
            paired and paired_mode is not ViewMode.STACKED_OVERLAY
        )
        # These tools currently have one-dataset export semantics. Keep them
        # unavailable rather than accidentally attaching an unmanaged grid layer.
        # Platforms without the capability (Atera) keep them off too.
        cortical = getattr(self, "_supports_cortical_depth", True)
        objects = getattr(self, "_supports_object_annotations", True)
        for widget in self._cortical_depth_tools():
            widget.setEnabled(not paired and cortical)
        for widget in self._object_annotation_tools():
            widget.setEnabled(not paired and objects)

    @property
    def recent_datasets(self) -> list[dict[str, str]]:
        """Return a copy of the persisted most-recently-opened dataset list."""
        return [dict(entry) for entry in self._recent_datasets]

    def _read_recent_datasets(self) -> list[dict[str, str]]:
        raw = self._settings.value(RECENT_DATASETS_SETTINGS_KEY, "")
        if not raw:
            return []
        try:
            entries = json.loads(str(raw))
        except (TypeError, ValueError, json.JSONDecodeError):
            log.warning("Ignoring unreadable recently viewed dataset settings.")
            return []
        if not isinstance(entries, list):
            return []

        cleaned: list[dict[str, str]] = []
        seen: set[tuple[str, ...]] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("kind", "")).lower() == "paired":
                merscope_path = str(entry.get("merscope_path", "")).strip()
                xenium_path = str(entry.get("xenium_path", "")).strip()
                try:
                    view_mode = ViewMode.coerce(
                        entry.get("view_mode", ViewMode.SIDE_BY_SIDE.value)
                    ).value
                except ValueError:
                    continue
                identity = ("paired", merscope_path, xenium_path)
                if not merscope_path or not xenium_path or identity in seen:
                    continue
                seen.add(identity)
                cleaned.append(
                    {
                        "kind": "paired",
                        "merscope_path": merscope_path,
                        "xenium_path": xenium_path,
                        "view_mode": view_mode,
                    }
                )
                if len(cleaned) >= MAX_RECENT_DATASETS:
                    break
                continue
            if str(entry.get("kind", "")).lower() == REGISTRATION_RECENT_KIND:
                path = str(entry.get("path", "")).strip()
                identity = (REGISTRATION_RECENT_KIND, path)
                if not path or identity in seen:
                    continue
                seen.add(identity)
                cleaned.append({"kind": REGISTRATION_RECENT_KIND, "path": path})
                if len(cleaned) >= MAX_RECENT_DATASETS:
                    break
                continue
            platform = str(entry.get("platform", "")).upper()
            path = str(entry.get("path", "")).strip()
            identity = ("standalone", path)
            if platform not in standalone_platforms() or not path or identity in seen:
                continue
            seen.add(identity)
            cleaned.append({"platform": platform, "path": path})
            if len(cleaned) >= MAX_RECENT_DATASETS:
                break
        return cleaned

    def _write_recent_datasets(self):
        self._settings.setValue(
            RECENT_DATASETS_SETTINGS_KEY,
            json.dumps(self._recent_datasets, separators=(",", ":")),
        )
        self._settings.sync()

    @staticmethod
    def _recent_dataset_label(entry: dict[str, str]) -> str:
        if entry.get("kind") == "paired":
            mode = ViewMode.coerce(entry.get("view_mode", "side-by-side"))
            merscope = ViewerControlPanel._recent_path_label(
                Path(entry["merscope_path"])
            )
            xenium = ViewerControlPanel._recent_path_label(Path(entry["xenium_path"]))
            return f"PAIRED ({mode.value}) — {merscope} + {xenium}"
        if entry.get("kind") == REGISTRATION_RECENT_KIND:
            return (
                "MANUAL REGISTRATION — "
                f"{ViewerControlPanel._recent_path_label(Path(entry['path']))}"
            )
        return (
            f"{platform_display_name(entry['platform'])} — "
            f"{ViewerControlPanel._recent_path_label(Path(entry['path']))}"
        )

    @staticmethod
    def _recent_path_label(path: Path) -> str:
        path = Path(path)
        if path.name.lower() == "spatialdata.zarr" and path.parent.name:
            return f"{path.parent.name}/{path.name}"
        return path.name or str(path)

    def _refresh_recent_dataset_list(self):
        self._recent_dataset_list.clear()
        if not self._recent_datasets:
            item = QListWidgetItem("No recent datasets yet")
            item.setFlags(Qt.NoItemFlags)
            self._recent_dataset_list.addItem(item)
            self._open_recent_dataset_button.setEnabled(False)
            return
        for entry in self._recent_datasets:
            item = QListWidgetItem(self._recent_dataset_label(entry))
            item.setData(Qt.UserRole, dict(entry))
            if entry.get("kind") == "paired":
                item.setToolTip(
                    f"MERSCOPE: {entry['merscope_path']}\n"
                    f"Xenium: {entry['xenium_path']}"
                )
            elif entry.get("kind") == REGISTRATION_RECENT_KIND:
                item.setToolTip(f"Manual registration store: {entry['path']}")
            else:
                item.setToolTip(entry["path"])
            self._recent_dataset_list.addItem(item)
        self._open_recent_dataset_button.setEnabled(False)

    def record_recent_dataset(self, platform: str, path) -> None:
        """Move a successfully opened SpatialData folder to the top of recents."""
        platform = str(platform).upper()
        normalized = str(Path(path).expanduser().absolute())
        entry = {"platform": platform, "path": normalized}
        self._recent_datasets = [
            existing
            for existing in self._recent_datasets
            if existing.get("path") != normalized
        ]
        self._recent_datasets.insert(0, entry)
        del self._recent_datasets[MAX_RECENT_DATASETS:]
        self._write_recent_datasets()
        self._refresh_recent_dataset_list()

    def record_recent_pair(
        self,
        merscope_path,
        xenium_path,
        view_mode: ViewMode | str,
    ) -> None:
        """Move one validated pair to the top of recents as a single entry."""
        merscope = str(Path(merscope_path).expanduser().absolute())
        xenium = str(Path(xenium_path).expanduser().absolute())
        entry = {
            "kind": "paired",
            "merscope_path": merscope,
            "xenium_path": xenium,
            "view_mode": ViewMode.coerce(view_mode).value,
        }
        self._recent_datasets = [
            existing
            for existing in self._recent_datasets
            if not (
                existing.get("kind") == "paired"
                and existing.get("merscope_path") == merscope
                and existing.get("xenium_path") == xenium
            )
        ]
        self._recent_datasets.insert(0, entry)
        del self._recent_datasets[MAX_RECENT_DATASETS:]
        self._write_recent_datasets()
        self._refresh_recent_dataset_list()

    def paired_dataset_loaded(
        self,
        merscope_path,
        xenium_path,
        view_mode: ViewMode | str,
    ) -> None:
        """Finalize UI state only after the controller validates both stores."""
        self.record_recent_pair(merscope_path, xenium_path, view_mode)
        self.dataset_open_requested.emit()

    def set_registration_mode(self, active: bool) -> None:
        """Enable the registration tab; disable single-dataset tools while a store is open."""
        active = bool(active)
        self._registration_active = active
        single_dataset_tools = (
            self._create_annotations_button,
            self._load_annotations_button,
            self._atlas_level_combo,
            self._show_atlas_regions_button,
            self._new_piece_button,
            self._apply_piece_button,
            self._snap_side_edges_button,
            self._validate_annotations_button,
            self._export_annotations_button,
            self._create_object_annotations_button,
            self._validate_object_annotations_button,
            self._export_object_annotations_button,
            self._load_object_annotations_button,
        )
        dataset_tools = (
            self._cellpose_channel_combo,
            self._cellpose_statistic_combo,
            self._cellpose_colormap_combo,
            self._load_cellpose_values_button,
            self._remove_cellpose_values_button,
            self._load_transcripts_button,
            self._unload_transcripts_button,
            self._load_selected_labels_button,
            self._unload_selected_shapes_button,
        )
        if active:
            self._dataset_combo.setEnabled(False)
            self._reload_button.setEnabled(False)
            for widget in single_dataset_tools + dataset_tools:
                widget.setEnabled(False)
            self._load_registration_button.setEnabled(self._load_registration_callback is not None)
        else:
            # Restores the dataset combo, Reload and annotation tools for standalone viewing.
            self.set_paired_view_mode(None)
            for widget in (
                self._load_transcripts_button,
                self._unload_transcripts_button,
                self._load_selected_labels_button,
                self._unload_selected_shapes_button,
            ):
                widget.setEnabled(True)
        if self._registration_widget is not None:
            self._registration_widget.setEnabled(active)
        hint = getattr(self, "_registration_hint", None)
        if hint is not None:
            hint.setVisible(not active)

    def select_registration_tab(self) -> None:
        index = self._registration_tab_index
        if index is None:
            return
        button = self._tab_group.button(index)
        if button is not None:
            button.setChecked(True)
        self._tab_stack.setCurrentIndex(index)

    def record_recent_registration(self, path) -> None:
        """Move a successfully opened registration store to the top of recents."""
        normalized = str(Path(path).expanduser().absolute())
        entry = {"kind": REGISTRATION_RECENT_KIND, "path": normalized}
        self._recent_datasets = [
            existing for existing in self._recent_datasets if existing.get("path") != normalized
        ]
        self._recent_datasets.insert(0, entry)
        del self._recent_datasets[MAX_RECENT_DATASETS:]
        self._write_recent_datasets()
        self._refresh_recent_dataset_list()

    def registration_dataset_loaded(self, path) -> None:
        """Finalize UI state only after the controller installed the registration session."""
        self.record_recent_registration(path)
        self.dataset_open_requested.emit()

    def _recent_browse_directory(self) -> str:
        if not self._recent_datasets:
            return ""
        recent = self._recent_datasets[0]
        if recent.get("kind") == REGISTRATION_RECENT_KIND:
            # Browse the folder that holds the store.
            candidate = Path(recent["path"]).parent
            return str(candidate) if candidate.exists() else ""
        path = Path(
            recent.get("merscope_path")
            if recent.get("kind") == "paired"
            else recent["path"]
        )
        candidate = path.parent if path.name.lower() == "spatialdata.zarr" else path
        return str(candidate) if candidate.exists() else ""

    # -- event handlers -----------------------------------------------------
    def _on_dataset_changed(self, text: str):
        if not text:
            return
        self._load_callback(str(text), False)

    def _on_reload_clicked(self):
        if self.current_dataset:
            self._load_callback(self.current_dataset, True)

    def _browse_zarr(self, title: str) -> str | None:
        path = QFileDialog.getExistingDirectory(
            self,
            title,
            self._recent_browse_directory(),
        )
        return path or None

    def _on_load_paired(self, mode: ViewMode | str = ViewMode.SIDE_BY_SIDE):
        mode = ViewMode.coerce(mode)
        merscope_path = self._browse_zarr(
            "Select the spatialdata.zarr folder for the MERSCOPE dataset"
        )
        if not merscope_path:
            return
        xenium_path = self._browse_zarr(
            "Select the spatialdata.zarr folder for the Xenium dataset"
        )
        if not xenium_path:
            return
        result = self._load_paired_callback(merscope_path, xenium_path, mode)
        if result is False:
            return
        if result is True:
            # Lightweight/synchronous callbacks used by embedders and tests can
            # acknowledge completion immediately. The normal controller returns
            # None while its validation worker runs and calls
            # paired_dataset_loaded only after a successful atomic install.
            self.paired_dataset_loaded(merscope_path, xenium_path, mode)

    def _on_load_registration(self):
        if self._load_registration_callback is None:
            self.set_status("Manual registration is unavailable in this build.")
            return
        path = self._browse_zarr(
            "Select a manual-registration store (<id>_prepared.zarr or <run_id>_registered.zarr)"
        )
        if not path:
            return
        result = self._load_registration_callback(path)
        if result is False:
            return
        if result is True:
            # Synchronous embedders/tests acknowledge immediately; the controller returns
            # None while the load runs and calls registration_dataset_loaded after the install.
            self.registration_dataset_loaded(path)

    def _on_switch_paired_view(self, mode: ViewMode | str):
        mode = ViewMode.coerce(mode)
        if self._switch_paired_view_callback is None:
            return
        result = self._switch_paired_view_callback(mode)
        if result is False:
            return
        self.set_paired_view_mode(mode)

    def _effective_standalone_platform(self, requested: str) -> str:
        """Platform the last standalone load opened as (falls back to ``requested``)."""
        callback = self._standalone_platform_callback
        effective = callback() if callback is not None else None
        if effective and str(effective).upper() in standalone_platforms():
            return str(effective).upper()
        return str(requested).upper()

    def _on_load_standalone(self, platform: str):
        platform = str(platform).upper()
        path = self._browse_zarr(
            f"Select the spatialdata.zarr folder for the {platform_display_name(platform)} dataset"
        )
        if not path:
            return
        result = self._load_standalone_callback(platform, path)
        if result is False or result is None:
            return
        self.record_recent_dataset(self._effective_standalone_platform(platform), path)
        self.dataset_open_requested.emit()

    def _on_load_standalone_merscope(self):
        self._on_load_standalone(MERSCOPE)

    def _on_load_standalone_xenium(self):
        self._on_load_standalone(XENIUM)

    def _on_load_standalone_atera(self):
        self._on_load_standalone(ATERA)

    def _on_recent_dataset_selection_changed(self, current, _previous):
        self._open_recent_dataset_button.setEnabled(
            current is not None and bool(current.data(Qt.UserRole))
        )

    def _on_recent_dataset_activated(self, item):
        self._open_recent_dataset_item(item)

    def _on_open_recent_dataset(self):
        self._open_recent_dataset_item(self._recent_dataset_list.currentItem())

    def _open_recent_dataset_item(self, item):
        entry = item.data(Qt.UserRole) if item is not None else None
        if not entry:
            return
        if entry.get("kind") == "paired":
            mode = ViewMode.coerce(entry.get("view_mode", "side-by-side"))
            result = self._load_paired_callback(
                str(entry["merscope_path"]),
                str(entry["xenium_path"]),
                mode,
            )
            if result is False:
                return
            if result is True:
                self.paired_dataset_loaded(
                    entry["merscope_path"], entry["xenium_path"], mode
                )
            return
        if entry.get("kind") == REGISTRATION_RECENT_KIND:
            if self._load_registration_callback is None:
                self.set_status("Manual registration is unavailable in this build.")
                return
            result = self._load_registration_callback(str(entry["path"]))
            if result is False:
                return
            if result is True:
                self.registration_dataset_loaded(entry["path"])
            return
        platform = str(entry["platform"])
        path = str(entry["path"])
        result = self._load_standalone_callback(platform, path)
        if result is False or result is None:
            return
        self.record_recent_dataset(self._effective_standalone_platform(platform), path)
        self.dataset_open_requested.emit()

    def _on_load_selected_labels(self):
        keys = self.selected_shape_keys()
        if not keys:
            self.set_status("No segmentation selected.")
            return
        self._load_selected_labels_callback(self.current_dataset, keys)

    def _on_unload_selected_shapes(self):
        keys = self.selected_shape_keys()
        if not keys:
            self.set_status("No segmentation selected.")
            return
        self._unload_selected_shapes_callback(self.current_dataset, keys)

    def _on_load_transcripts(self):
        self._load_transcripts_callback(self.current_dataset)

    def _on_unload_transcripts(self):
        self._unload_transcripts_callback(self.current_dataset)

    def _on_load_selected_image(self):
        entries = self.selected_image_entries()
        if not entries:
            self.set_status("No image channel selected.")
            return
        self._load_selected_image_callback(self.current_dataset, entries)

    def _on_load_all_images(self):
        self._load_all_images_callback(self.current_dataset)

    def _on_unload_selected_image(self):
        entries = self.selected_image_entries()
        if not entries:
            self.set_status("No image channel selected.")
            return
        self._unload_selected_image_callback(self.current_dataset, entries)

    def _on_load_cellpose_values(self):
        if not self._load_cellpose_values_button.isEnabled():
            self.set_status("Per-cell statistic overlay is not available for this dataset.")
            return
        self._load_cellpose_values_callback(
            self.current_dataset,
            str(self._cellpose_channel_combo.currentText()),
            str(self._cellpose_statistic_combo.currentText()),
            str(self._cellpose_colormap_combo.currentText()),
        )

    def _on_remove_cellpose_values(self):
        self._remove_cellpose_values_callback(self.current_dataset)

    def _on_create_annotations(self):
        self._create_annotation_layers_callback(self.current_dataset)
        self._set_annotation_piece_callback(self.current_dataset, self.current_annotation_piece())

    def _on_piece_changed(self, text: str):
        piece_id = str(text).strip()
        if piece_id:
            self._set_annotation_piece_callback(self.current_dataset, piece_id)

    def _on_new_piece(self):
        existing = {str(self._piece_combo.itemText(idx)) for idx in range(self._piece_combo.count())}
        next_idx = 1
        while f"piece_{next_idx}" in existing:
            next_idx += 1
        piece_id = f"piece_{next_idx}"
        self._piece_combo.addItem(piece_id)
        self._piece_combo.setCurrentText(piece_id)

    def _on_apply_piece(self):
        piece_id = self.current_annotation_piece()
        try:
            changed = self._apply_annotation_piece_callback(self.current_dataset, piece_id)
        except Exception as exc:
            self.set_status(f"Apply piece failed: {exc}")
            QMessageBox.warning(self, "Apply Piece To Selection", str(exc))
            return
        self.set_status(f"Applied {piece_id} to {changed} selected annotation shape(s).")

    def _on_snap_side_edges(self):
        try:
            snapped = self._snap_annotation_side_edges_callback(self.current_dataset)
        except Exception as exc:
            self.set_status(f"Boundary snapping failed: {exc}")
            QMessageBox.warning(self, "Snap Boundaries To Edge", str(exc))
            return
        if snapped:
            self.set_status("Pial/WM endpoints snapped to the tissue edge.")

    def _on_validate_annotations(self):
        try:
            result = self._validate_annotation_callback(self.current_dataset)
        except Exception as exc:
            self.set_status(f"Annotation validation failed: {exc}")
            QMessageBox.warning(self, "Validate Annotations", str(exc))
            return
        self._show_annotation_validation_result("Validate Annotations", result)

    def _atlas_or_chosen_file(self, name: str, title: str, *, offer_other: bool = False) -> Path | None:
        """Return the registration's own file, or ask for one.

        With ``offer_other`` the user can choose another file, such as an
        earlier export, although the registration has its own.
        """
        found = None
        if self._find_atlas_file_callback is not None:
            found = self._find_atlas_file_callback(self.current_dataset, name)
        if found is not None:
            buttons = QMessageBox.StandardButton
            answer = buttons.Yes
            if offer_other:
                answer = QMessageBox.question(
                    self,
                    title,
                    "Load the automatic lines of register_ccf?\n\nChoose No to open another file, "
                    "such as lines you corrected and exported before.",
                    buttons.Yes | buttons.No | buttons.Cancel,
                    buttons.Yes,
                )
            if answer == buttons.Yes:
                return Path(found)
            if answer != buttons.No:
                return None
        path, _selected_filter = QFileDialog.getOpenFileName(
            self, title, "", "GeoJSON (*.geojson *.json);;All files (*)"
        )
        return Path(path) if path else None

    def _on_load_annotations(self):
        if self._load_annotations_callback is None:
            return
        try:
            path = self._atlas_or_chosen_file(ATLAS_CORTICAL_LINES_NAME, "Load Pia/WM Lines", offer_other=True)
            if path is not None:
                self._load_annotations_callback(self.current_dataset, path)
                self._show_loaded_pieces()
        except Exception as exc:
            self.set_status(f"Loading cortical-depth lines failed: {exc}")
            QMessageBox.warning(self, "Load Pia/WM Lines", str(exc))

    def _show_loaded_pieces(self):
        """List the pieces of the drawing layers and select the current one."""
        if self._annotation_pieces_callback is None:
            return
        piece_ids, current = self._annotation_pieces_callback(self.current_dataset)
        # Filling the box must not send its old piece back to the drawing layers.
        self._piece_combo.blockSignals(True)
        try:
            listed = {str(self._piece_combo.itemText(idx)) for idx in range(self._piece_combo.count())}
            self._piece_combo.addItems([piece_id for piece_id in piece_ids if piece_id not in listed])
            self._piece_combo.setCurrentText(current)
        finally:
            self._piece_combo.blockSignals(False)

    def _on_show_atlas_regions(self):
        if self._show_atlas_regions_callback is None:
            return
        level = str(self._atlas_level_combo.currentText())
        try:
            path = self._atlas_or_chosen_file(f"ccf_regions_{level}.geojson", "Show Region Borders")
            if path is not None:
                self._show_atlas_regions_callback(self.current_dataset, path, level)
        except Exception as exc:
            self.set_status(f"Showing atlas regions failed: {exc}")
            QMessageBox.warning(self, "Show Region Borders", str(exc))

    def _on_export_annotations(self):
        default_name = f"{self.current_dataset.lower()}_cortical_depth_annotations.geojson"
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Cortical Depth Annotations",
            default_name,
            "GeoJSON (*.geojson *.json);;All files (*)",
        )
        if not path:
            return
        try:
            result = self._export_annotation_callback(self.current_dataset, Path(path))
        except Exception as exc:
            self.set_status(f"Annotation export failed: {exc}")
            QMessageBox.warning(self, "Export Combined GeoJSON", str(exc))
            return
        if not getattr(result, "ok", False):
            errors = "\n".join(f"- {message}" for message in getattr(result, "errors", ()))
            choice = QMessageBox.question(
                self,
                "Export Combined GeoJSON",
                (
                    "Validation failed, so this file may not run in MerXen.\n\n"
                    f"{errors}\n\n"
                    "Save the current annotations anyway for debugging?"
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if choice == QMessageBox.Yes:
                try:
                    result = self._export_annotation_callback(self.current_dataset, Path(path), allow_invalid=True)
                except Exception as exc:
                    self.set_status(f"Debug annotation export failed: {exc}")
                    QMessageBox.warning(self, "Export Combined GeoJSON", str(exc))
                    return
                self.set_status(f"Saved validation-failed annotations for debugging: {path}")
                QMessageBox.information(
                    self,
                    "Export Combined GeoJSON",
                    (
                        "Saved annotations for debugging.\n\n"
                        f"{path}\n\n"
                        "The file includes napari_compare_validation with the validation errors."
                    ),
                )
                return
        self._show_annotation_validation_result("Export Combined GeoJSON", result, export_path=Path(path))

    def _show_annotation_validation_result(self, title: str, result, export_path: Path | None = None):
        errors = list(getattr(result, "errors", ()))
        warnings_ = list(getattr(result, "warnings", ()))
        if errors:
            text = "Export blocked:\n\n" + "\n".join(f"- {message}" for message in errors)
            if warnings_:
                text += "\n\nWarnings:\n" + "\n".join(f"- {message}" for message in warnings_)
            QMessageBox.warning(self, title, text)
            return

        text = "Annotations are valid."
        if export_path is not None:
            text = f"Exported:\n{export_path}"
        if getattr(result, "has_atlas_outlines", False):
            text += "\n\nThe brain and fibre-tract outlines of the loaded atlas match are included."
        if warnings_:
            text += "\n\nWarnings:\n" + "\n".join(f"- {message}" for message in warnings_)
            QMessageBox.information(self, title, text)
            return
        QMessageBox.information(self, title, text)

    def _on_create_object_annotations(self):
        object_name = self._object_name_input.text().strip()
        if not object_name:
            QMessageBox.warning(
                self,
                "Create Named Object Layer",
                "Enter an object set name, such as 'Amyloid plaques'.",
            )
            return
        try:
            self._create_object_annotation_callback(
                self.current_dataset,
                object_name,
            )
        except Exception as exc:
            self.set_status(f"Object-layer creation failed: {exc}")
            QMessageBox.warning(self, "Create Named Object Layer", str(exc))

    def _on_validate_object_annotations(self):
        try:
            result = self._validate_object_annotations_callback(self.current_dataset)
        except Exception as exc:
            self.set_status(f"Object annotation validation failed: {exc}")
            QMessageBox.warning(self, "Validate Object Annotations", str(exc))
            return
        self._show_object_annotation_result("Validate Object Annotations", result)

    def _on_export_object_annotations(self):
        default_name = (
            f"{self.current_dataset.lower()}_distance_object_annotations.geojson"
        )
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Object Annotations",
            default_name,
            "GeoJSON (*.geojson *.json);;All files (*)",
        )
        if not path:
            return
        try:
            result = self._export_object_annotations_callback(
                self.current_dataset,
                Path(path),
            )
        except Exception as exc:
            self.set_status(f"Object annotation export failed: {exc}")
            QMessageBox.warning(self, "Export Object GeoJSON", str(exc))
            return
        self._show_object_annotation_result(
            "Export Object GeoJSON",
            result,
            export_path=Path(path),
        )

    def _on_load_object_annotations(self):
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Load Object Annotations",
            "",
            "GeoJSON (*.geojson *.json);;All files (*)",
        )
        if not path:
            return
        try:
            self._load_object_annotations_callback(
                self.current_dataset,
                Path(path),
            )
        except Exception as exc:
            self.set_status(f"Object annotation load failed: {exc}")
            QMessageBox.warning(self, "Load Object GeoJSON", str(exc))

    def _show_object_annotation_result(
        self,
        title: str,
        result,
        export_path: Path | None = None,
    ):
        errors = list(getattr(result, "errors", ()))
        warnings_ = list(getattr(result, "warnings", ()))
        if errors:
            text = "Object annotations are invalid:\n\n" + "\n".join(
                f"- {message}" for message in errors
            )
            QMessageBox.warning(self, title, text)
            return
        text = "Object annotations are valid."
        if export_path is not None:
            text = f"Exported:\n{export_path}"
        if warnings_:
            text += "\n\nWarnings:\n" + "\n".join(
                f"- {message}" for message in warnings_
            )
        QMessageBox.information(self, title, text)


def _rgba_to_qcolor(rgba) -> QColor:
    r, g, b, a = (float(v) for v in rgba)
    color = QColor()
    color.setRgbF(max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)), max(0.0, min(1.0, a)))
    return color


def make_gene_marker_pixmap(rgba, symbol: str, px: int = 20) -> QPixmap:
    """Draw a napari point ``symbol`` in ``rgba`` as a small QPixmap legend icon."""
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    try:
        painter.setRenderHint(QPainter.Antialiasing, True)
        color = _rgba_to_qcolor(rgba)
        m = 2.0
        lo, hi = m, px - m
        cx = cy = px / 2.0
        r = (px - 2.0 * m) / 2.0
        fill = QBrush(color)
        line = QPen(color)
        line.setWidthF(max(1.6, px * 0.14))
        line.setCapStyle(Qt.RoundCap)
        no_pen = QPen(Qt.NoPen)
        sym = str(symbol)

        def poly(points):
            return QPolygonF([QPointF(x, y) for x, y in points])

        if sym == "ring":
            painter.setBrush(Qt.NoBrush)
            ring_pen = QPen(color)
            ring_pen.setWidthF(max(1.6, px * 0.14))
            painter.setPen(ring_pen)
            painter.drawEllipse(QPointF(cx, cy), r * 0.9, r * 0.9)
        elif sym == "square":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawRect(QRectF(lo, lo, hi - lo, hi - lo))
        elif sym == "diamond":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawPolygon(poly([(cx, lo), (hi, cy), (cx, hi), (lo, cy)]))
        elif sym == "cross":
            painter.setPen(line)
            painter.drawLine(QPointF(cx, lo), QPointF(cx, hi))
            painter.drawLine(QPointF(lo, cy), QPointF(hi, cy))
        elif sym == "x":
            painter.setPen(line)
            painter.drawLine(QPointF(lo, lo), QPointF(hi, hi))
            painter.drawLine(QPointF(lo, hi), QPointF(hi, lo))
        elif sym == "triangle_up":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawPolygon(poly([(cx, lo), (hi, hi), (lo, hi)]))
        elif sym == "triangle_down":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawPolygon(poly([(lo, lo), (hi, lo), (cx, hi)]))
        elif sym == "star":
            import math

            pts = []
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = r if k % 2 == 0 else r * 0.42
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawPolygon(poly(pts))
        elif sym in ("arrow", "tailed_arrow"):
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawPolygon(poly([(cx, lo), (hi, cy), (cx + r * 0.35, cy), (cx + r * 0.35, hi), (cx - r * 0.35, hi), (cx - r * 0.35, cy), (lo, cy)]))
        elif sym == "hbar":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawRect(QRectF(lo, cy - r * 0.35, hi - lo, r * 0.7))
        elif sym == "vbar":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawRect(QRectF(cx - r * 0.35, lo, r * 0.7, hi - lo))
        elif sym == "clobber":
            painter.setPen(no_pen)
            painter.setBrush(fill)
            cr = r * 0.5
            painter.drawEllipse(QPointF(cx, lo + cr), cr, cr)
            painter.drawEllipse(QPointF(lo + cr, hi - cr), cr, cr)
            painter.drawEllipse(QPointF(hi - cr, hi - cr), cr, cr)
        else:  # disc (default)
            painter.setPen(no_pen)
            painter.setBrush(fill)
            painter.drawEllipse(QPointF(cx, cy), r, r)
    finally:
        painter.end()
    return pm


class _GroupHeaderLabel(QLabel):
    """A group heading that emits ``clicked`` when pressed (cell-type panel)."""

    clicked = Signal()

    def mousePressEvent(self, event):  # noqa: N802 (Qt override)
        self.clicked.emit()
        super().mousePressEvent(event)


#: Fixed row height (px) of the gene list. Every row -- gene or group heading --
#: has the same height so the view can use uniform item sizes and lay out a
#: 25k-row Atera panel without asking each row for its size.
GENE_LIST_ROW_HEIGHT = 26
#: Marker icon size drawn beside each gene.
GENE_LIST_ICON_PX = 22
#: Panels with more rows than this debounce the filter box instead of filtering
#: on every keystroke.
GENE_FILTER_DEBOUNCE_ROWS = 2000
GENE_FILTER_DEBOUNCE_MS = 120
#: Visible rows of the pinned "Selected" list in selection mode.
GENE_SELECTED_LIST_ROWS = 6

_GENE_NAME_ROLE = int(Qt.UserRole) + 1
_GENE_IS_HEADER_ROLE = int(Qt.UserRole) + 2
_GENE_HEADER_RGBA_ROLE = int(Qt.UserRole) + 3
_GENE_HEADER_TITLE_ROLE = int(Qt.UserRole) + 4
_GENE_HEADER_COLLAPSIBLE_ROLE = int(Qt.UserRole) + 5
_GENE_HEADER_COLLAPSED_ROLE = int(Qt.UserRole) + 6


def _check_state_is_on(value) -> bool:
    """True for a checked CheckStateRole value (int under PyQt5, enum under Qt6)."""
    raw = getattr(value, "value", value)
    try:
        return int(raw) == int(getattr(Qt.Checked, "value", Qt.Checked))
    except (TypeError, ValueError):
        return bool(value)


def _visual_icon_key(visual) -> tuple:
    rgba = getattr(visual, "rgba", (1.0, 1.0, 1.0, 1.0))
    symbol = str(getattr(visual, "symbol", "disc"))
    return tuple(round(float(v), 4) for v in rgba) + (symbol,)


class GeneListModel(QAbstractListModel):
    """Every row of the gene panel: group headings and gene rows, in layout order.

    State lives in numpy arrays indexed by gene (``checked``, ``is_control``,
    the lowercased names used by the filter) and by row (header flag, gene
    index, group index), so filtering and bulk toggles never loop over Qt
    items. A gene's tick is stored once; every view row showing that gene
    reads it. Ticking a row goes through ``check_handler(gene, on) -> bool`` so
    the owner can refuse it (selection-mode cap); an accepted change emits
    :attr:`check_toggled`.
    """

    check_toggled = Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.check_handler = None
        self.panel_mode = GENE_PANEL_MODE_FULL
        self._icon_cache: dict[tuple, QIcon] = {}
        self._reset_arrays()

    # -- construction -------------------------------------------------------
    def _reset_arrays(self) -> None:
        self.genes: list[str] = []
        self.gene_index: dict[str, int] = {}
        self.gene_text: list[str] = []
        self.gene_lower = np.empty(0, dtype=str)
        self.is_control = np.zeros(0, dtype=bool)
        self.checked = np.zeros(0, dtype=bool)
        self.gene_row = np.zeros(0, dtype=np.int64)
        self.row_is_header = np.zeros(0, dtype=bool)
        self.row_gene = np.zeros(0, dtype=np.int64)
        self.row_group = np.zeros(0, dtype=np.int64)
        self.header_rows = np.zeros(0, dtype=np.int64)
        self.header_titles: list[str] = []
        self.header_rgba: list[tuple] = []
        self.header_collapsible = np.zeros(0, dtype=bool)
        self.collapsed = np.zeros(0, dtype=bool)
        self.group_genes: list[np.ndarray] = []
        self.gene_visuals: dict = {}

    def set_rows(
        self,
        layout: list[tuple],
        gene_visuals: Mapping,
        gene_counts: Mapping,
        control_genes: set,
        enabled_genes: set,
        labels: Mapping,
        ordering: str,
        panel_mode: str = GENE_PANEL_MODE_FULL,
    ) -> None:
        """Rebuild every row from a ``("header", title, rgba)`` / ``("gene", name)`` layout."""
        self.beginResetModel()
        try:
            self._reset_arrays()
            self.panel_mode = str(panel_mode)
            self.gene_visuals = dict(gene_visuals)
            row_is_header: list[bool] = []
            row_gene: list[int] = []
            row_group: list[int] = []
            header_rows: list[int] = []
            group_members: list[list[int]] = []
            gene_row: list[int] = []
            alphabetical = str(ordering) == "alphabetical"
            group = -1
            for entry in layout:
                if entry[0] == "header":
                    group = len(self.header_titles)
                    header_rows.append(len(row_is_header))
                    self.header_titles.append(str(entry[1]))
                    self.header_rgba.append(tuple(entry[2]) if entry[2] is not None else (0.6, 0.6, 0.6, 1.0))
                    group_members.append([])
                    row_is_header.append(True)
                    row_gene.append(-1)
                    row_group.append(group)
                    continue
                gene = str(entry[1])
                gi = self.gene_index.get(gene)
                if gi is None:
                    gi = len(self.genes)
                    self.gene_index[gene] = gi
                    self.genes.append(gene)
                    count = int(gene_counts.get(gene, 0))
                    text = f"{gene}    ({count:,})"
                    if alphabetical and labels.get(gene):
                        text = f"{text}    ·  {labels[gene]}"
                    self.gene_text.append(text)
                    gene_row.append(len(row_is_header))
                if group >= 0:
                    group_members[group].append(gi)
                row_is_header.append(False)
                row_gene.append(gi)
                row_group.append(group)
            self.row_is_header = np.asarray(row_is_header, dtype=bool)
            self.row_gene = np.asarray(row_gene, dtype=np.int64)
            self.row_group = np.asarray(row_group, dtype=np.int64)
            self.header_rows = np.asarray(header_rows, dtype=np.int64)
            self.gene_row = np.asarray(gene_row, dtype=np.int64)
            self.group_genes = [np.asarray(m, dtype=np.int64) for m in group_members]
            self.gene_lower = np.char.lower(np.asarray(self.genes, dtype=str)) if self.genes else np.empty(0, dtype=str)
            controls = {str(g) for g in control_genes}
            enabled = {str(g) for g in enabled_genes}
            self.is_control = np.fromiter((g in controls for g in self.genes), dtype=bool, count=len(self.genes))
            self.checked = np.fromiter((g in enabled for g in self.genes), dtype=bool, count=len(self.genes))
            # In selection mode a heading whose genes are all controls folds away
            # (its rows hide) instead of disappearing, so the control features
            # stay discoverable with their count.
            self.header_collapsible = np.asarray(
                [
                    self.panel_mode == GENE_PANEL_MODE_SELECTION
                    and len(members) > 0
                    and bool(np.all(self.is_control[members]))
                    for members in self.group_genes
                ],
                dtype=bool,
            )
            self.collapsed = self.header_collapsible.copy()
        finally:
            self.endResetModel()

    # -- Qt model API -------------------------------------------------------
    def rowCount(self, parent=QModelIndex()):  # noqa: N802 (Qt override)
        return 0 if parent.isValid() else int(len(self.row_is_header))

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        if self.row_is_header[index.row()]:
            return Qt.ItemIsEnabled
        return Qt.ItemIsEnabled | Qt.ItemIsUserCheckable

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        return self.row_data(int(index.row()), role)

    def row_data(self, row: int, role):
        if row < 0 or row >= len(self.row_is_header):
            return None
        role = int(role)
        if self.row_is_header[row]:
            group = int(self.row_group[row])
            title = self.header_titles[group]
            if role == int(Qt.DisplayRole):
                if self.panel_mode == GENE_PANEL_MODE_SELECTION:
                    return f"{title}  ({len(self.group_genes[group]):,})"
                return title
            if role == _GENE_IS_HEADER_ROLE:
                return True
            if role == _GENE_HEADER_TITLE_ROLE:
                return title
            if role == _GENE_HEADER_RGBA_ROLE:
                return self.header_rgba[group]
            if role == _GENE_HEADER_COLLAPSIBLE_ROLE:
                return bool(self.header_collapsible[group])
            if role == _GENE_HEADER_COLLAPSED_ROLE:
                return bool(self.collapsed[group])
            if role == int(Qt.ToolTipRole):
                if self.header_collapsible[group]:
                    return "Click to show / hide the control features"
                return "Click to show / hide all genes in this group"
            return None
        return self.gene_data(int(self.row_gene[row]), role)

    def gene_data(self, gi: int, role):
        role = int(role)
        if gi < 0 or gi >= len(self.genes):
            return None
        if role == int(Qt.DisplayRole):
            return self.gene_text[gi]
        if role == int(Qt.CheckStateRole):
            return Qt.Checked if self.checked[gi] else Qt.Unchecked
        if role == int(Qt.DecorationRole):
            return self._icon_for(self.genes[gi])
        if role == _GENE_NAME_ROLE:
            return self.genes[gi]
        if role == _GENE_IS_HEADER_ROLE:
            return False
        return None

    def setData(self, index, value, role=Qt.EditRole):  # noqa: N802 (Qt override)
        if not index.isValid() or int(role) != int(Qt.CheckStateRole):
            return False
        row = int(index.row())
        if self.row_is_header[row]:
            return False
        return self.request_check(int(self.row_gene[row]), _check_state_is_on(value))

    # -- checks -------------------------------------------------------------
    def request_check(self, gi: int, on: bool) -> bool:
        """Tick/untick gene ``gi`` as a user action (the handler may refuse)."""
        on = bool(on)
        if bool(self.checked[gi]) == on:
            return True
        gene = self.genes[gi]
        if self.check_handler is not None and not self.check_handler(gene, on):
            return False
        self.set_checked(np.asarray([gi], dtype=np.int64), on)
        self.check_toggled.emit(gene, on)
        return True

    def set_checked(self, gene_indices, on: bool) -> None:
        """Set ticks for ``gene_indices`` and emit ONE dataChanged over their rows."""
        idx = np.asarray(gene_indices, dtype=np.int64)
        if idx.size == 0:
            return
        self.checked[idx] = bool(on)
        self._emit_rows_changed(self.gene_row[idx], [int(Qt.CheckStateRole)])

    def set_checked_mask(self, mask: np.ndarray) -> None:
        """Replace every tick at once (one dataChanged)."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.checked.shape:
            return
        changed = np.flatnonzero(mask != self.checked)
        self.checked = mask.copy()
        if changed.size:
            self._emit_rows_changed(self.gene_row[changed], [int(Qt.CheckStateRole)])

    def set_gene_visuals(self, visuals: Mapping) -> None:
        """Update marker icons for some genes (one DecorationRole dataChanged)."""
        rows = []
        for gene, visual in visuals.items():
            gi = self.gene_index.get(str(gene))
            if gi is None:
                continue
            self.gene_visuals[str(gene)] = visual
            rows.append(int(self.gene_row[gi]))
        if rows:
            self._emit_rows_changed(np.asarray(rows, dtype=np.int64), [int(Qt.DecorationRole)])

    def refresh_decorations(self) -> None:
        if len(self.row_is_header):
            self._emit_rows_changed(
                np.asarray([0, len(self.row_is_header) - 1], dtype=np.int64),
                [int(Qt.DecorationRole)],
            )

    def set_collapsed(self, group: int, collapsed: bool) -> None:
        self.collapsed[int(group)] = bool(collapsed)
        row = int(self.header_rows[int(group)])
        self._emit_rows_changed(np.asarray([row], dtype=np.int64), [_GENE_HEADER_COLLAPSED_ROLE])

    def _emit_rows_changed(self, rows: np.ndarray, roles: list[int]) -> None:
        if rows.size == 0:
            return
        top = self.index(int(rows.min()), 0)
        bottom = self.index(int(rows.max()), 0)
        self.dataChanged.emit(top, bottom, roles)

    def _icon_for(self, gene: str):
        visual = self.gene_visuals.get(gene)
        if visual is None:
            return None
        key = _visual_icon_key(visual)
        icon = self._icon_cache.get(key)
        if icon is None:
            icon = QIcon(make_gene_marker_pixmap(key[:4], key[4], px=GENE_LIST_ICON_PX))
            self._icon_cache[key] = icon
        return icon

    # -- filtering ----------------------------------------------------------
    def gene_match_mask(self, text: str) -> np.ndarray:
        """Genes matching the filter text, computed once with numpy.

        A single word matches as a case-insensitive substring. Text containing
        a comma or whitespace is treated as a pasted gene list: each token must
        match a gene name exactly (case-insensitive).
        """
        n = len(self.genes)
        text = str(text or "").strip()
        if not text or n == 0:
            return np.ones(n, dtype=bool)
        if any(sep in text for sep in (",", ";")) or any(ch.isspace() for ch in text):
            tokens = [t for t in re.split(r"[\s,;]+", text.lower()) if t]
            return np.isin(self.gene_lower, np.asarray(tokens, dtype=str))
        return np.char.find(self.gene_lower, text.lower()) >= 0

    def row_accept_mask(self, text: str, show_controls: bool) -> np.ndarray:
        """Which rows survive the filter, including group headings.

        A gene row shows when its gene matches the text, it is not a hidden
        control, and its heading is not folded. A heading shows while any gene
        beneath it would show; a foldable (control) heading shows while any of
        its genes matches the text, so its count stays visible while folded.
        """
        n_rows = len(self.row_is_header)
        if n_rows == 0:
            return np.zeros(0, dtype=bool)
        match = self.gene_match_mask(text)
        visible_gene = match & (bool(show_controls) | ~self.is_control)
        gene_rows = ~self.row_is_header
        safe_gene = np.where(gene_rows, self.row_gene, 0)
        safe_group = np.where(self.row_group >= 0, self.row_group, 0)
        in_group = self.row_group >= 0
        collapsible_row = in_group & self.header_collapsible[safe_group] if len(self.header_collapsible) else np.zeros(n_rows, dtype=bool)
        collapsed_row = in_group & self.collapsed[safe_group] if len(self.collapsed) else np.zeros(n_rows, dtype=bool)
        child_visible = gene_rows & np.where(collapsible_row, match[safe_gene], visible_gene[safe_gene])
        accept = child_visible & ~collapsed_row
        if self.header_rows.size:
            basis = np.where(collapsible_row, gene_rows & match[safe_gene], child_visible)
            basis = basis & gene_rows
            any_child = np.add.reduceat(basis.astype(np.int64), self.header_rows) > 0
            accept[self.header_rows] = any_child
        return accept


class GeneFilterProxy(QAbstractListModel):
    """The filtered view of a :class:`GeneListModel`.

    ``set_accept_mask`` takes the precomputed per-row boolean array; the visible
    rows are its ``flatnonzero`` and the inverse map is one numpy scatter, so a
    keystroke on a 25k-row panel costs a few milliseconds instead of a Python
    ``filterAcceptsRow`` call per row.
    """

    def __init__(self, source: GeneListModel, parent=None):
        super().__init__(parent)
        self._source = source
        self._accept = np.zeros(0, dtype=bool)
        self._rows = np.zeros(0, dtype=np.int64)
        self._inverse = np.zeros(0, dtype=np.int64)
        source.dataChanged.connect(self._on_source_data_changed)
        source.modelReset.connect(self._on_source_reset)

    def source_model(self) -> GeneListModel:
        return self._source

    def filter_accepts_row(self, source_row: int) -> bool:
        return 0 <= int(source_row) < len(self._accept) and bool(self._accept[int(source_row)])

    def set_accept_mask(self, accept: np.ndarray) -> None:
        accept = np.asarray(accept, dtype=bool)
        self.beginResetModel()
        try:
            self._accept = accept
            self._rows = np.flatnonzero(accept).astype(np.int64)
            self._inverse = np.full(len(accept), -1, dtype=np.int64)
            self._inverse[self._rows] = np.arange(len(self._rows), dtype=np.int64)
        finally:
            self.endResetModel()

    def map_to_source(self, row: int) -> int:
        return int(self._rows[int(row)])

    def map_from_source(self, source_row: int) -> int:
        if 0 <= int(source_row) < len(self._inverse):
            return int(self._inverse[int(source_row)])
        return -1

    def rowCount(self, parent=QModelIndex()):  # noqa: N802 (Qt override)
        return 0 if parent.isValid() else int(len(self._rows))

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        return self._source.flags(self._source.index(self.map_to_source(index.row()), 0))

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self._rows):
            return None
        return self._source.row_data(self.map_to_source(index.row()), role)

    def setData(self, index, value, role=Qt.EditRole):  # noqa: N802 (Qt override)
        if not index.isValid():
            return False
        return self._source.setData(self._source.index(self.map_to_source(index.row()), 0), value, role)

    def _on_source_reset(self):
        self.set_accept_mask(np.zeros(self._source.rowCount(), dtype=bool))

    def _on_source_data_changed(self, top, bottom, roles=None):
        if not len(self._rows):
            return
        lo = int(np.searchsorted(self._rows, int(top.row()), side="left"))
        hi = int(np.searchsorted(self._rows, int(bottom.row()), side="right")) - 1
        if hi < lo:
            return
        self.dataChanged.emit(self.index(lo, 0), self.index(hi, 0), list(roles or []))


class GeneSelectionModel(QAbstractListModel):
    """The pinned "Selected" list of selection mode (at most the slot cap)."""

    def __init__(self, source: GeneListModel, parent=None):
        super().__init__(parent)
        self._source = source
        self._genes: list[int] = []
        source.dataChanged.connect(self._on_source_data_changed)

    def set_genes(self, gene_indices: list[int]) -> None:
        self.beginResetModel()
        self._genes = [int(gi) for gi in gene_indices]
        self.endResetModel()

    def genes(self) -> list[str]:
        return [self._source.genes[gi] for gi in self._genes]

    def rowCount(self, parent=QModelIndex()):  # noqa: N802 (Qt override)
        return 0 if parent.isValid() else len(self._genes)

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        return Qt.ItemIsEnabled | Qt.ItemIsUserCheckable

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self._genes):
            return None
        return self._source.gene_data(self._genes[index.row()], role)

    def setData(self, index, value, role=Qt.EditRole):  # noqa: N802 (Qt override)
        if not index.isValid() or int(role) != int(Qt.CheckStateRole):
            return False
        return self._source.request_check(self._genes[index.row()], _check_state_is_on(value))

    def _on_source_data_changed(self, _top, _bottom, roles=None):
        if self._genes:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self._genes) - 1, 0), list(roles or []))


class _GeneRowDelegate(QStyledItemDelegate):
    """Paints group headings and makes a click anywhere on a gene row toggle it."""

    def sizeHint(self, option, index):  # noqa: N802 (Qt override)
        # A narrow width: list-mode rows stretch to the viewport anyway, and long
        # names elide instead of forcing a horizontal scroll bar.
        return QSize(120, GENE_LIST_ROW_HEIGHT)

    def paint(self, painter, option, index):
        if not index.data(_GENE_IS_HEADER_ROLE):
            super().paint(painter, option, index)
            return
        painter.save()
        try:
            rect = option.rect
            state = getattr(QStyle, "State_MouseOver", None)
            if state is None:
                state = QStyle.StateFlag.State_MouseOver
            if option.state & state:
                painter.fillRect(rect, QColor(255, 255, 255, 20))
            rgba = index.data(_GENE_HEADER_RGBA_ROLE) or (0.6, 0.6, 0.6, 1.0)
            painter.fillRect(QRect(rect.left() + 2, rect.top() + 3, 7, rect.height() - 6), _rgba_to_qcolor(rgba))
            font = QFont(option.font)
            font.setBold(True)
            if font.pointSizeF() > 0:
                font.setPointSizeF(font.pointSizeF() * 1.12)
            painter.setFont(font)
            painter.setPen(option.palette.color(QPalette.Text))
            text = str(index.data(Qt.DisplayRole) or "")
            if index.data(_GENE_HEADER_COLLAPSIBLE_ROLE):
                text = ("▸ " if index.data(_GENE_HEADER_COLLAPSED_ROLE) else "▾ ") + text
            painter.drawText(rect.adjusted(16, 0, -4, 0), int(Qt.AlignVCenter | Qt.AlignLeft), text)
        finally:
            painter.restore()

    def editorEvent(self, event, model, option, index):  # noqa: N802 (Qt override)
        if index.data(_GENE_IS_HEADER_ROLE):
            return False
        etype = event.type()
        if etype in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            return event.button() == Qt.LeftButton
        if etype == QEvent.MouseButtonRelease:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            if event.button() != Qt.LeftButton or not option.rect.contains(pos):
                return False
            on = not _check_state_is_on(index.data(Qt.CheckStateRole))
            model.setData(index, Qt.Checked if on else Qt.Unchecked, Qt.CheckStateRole)
            return True
        return super().editorEvent(event, model, option, index)


def _make_gene_list_view() -> QListView:
    view = QListView()
    view.setSelectionMode(QAbstractItemView.NoSelection)
    view.setUniformItemSizes(True)
    view.setMouseTracking(True)
    view.setEditTriggers(QAbstractItemView.NoEditTriggers)
    view.setIconSize(QSize(GENE_LIST_ICON_PX, GENE_LIST_ICON_PX))
    view.setTextElideMode(Qt.ElideRight)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    view.setItemDelegate(_GeneRowDelegate(view))
    return view


class GeneInspectorWidget(QWidget):
    """Right-dock panel listing every gene with a colour+shape marker and toggle.

    The list is a virtualised ``QListView`` over :class:`GeneListModel` through
    :class:`GeneFilterProxy`, so a 25k-feature Atera panel populates and
    filters in milliseconds. Two modes:

    * ``full`` (MERSCOPE / Xenium panels): every gene listed and ticked by
      default, "Show all genes" toggles them all, controls hidden until asked.
    * ``selection`` (Atera, or any panel above
      :data:`GENE_SELECTION_MODE_FEATURE_THRESHOLD` features): nothing ticked
      by default, the search box takes focus, ticked genes are pinned in a
      "Selected (k/cap)" list and ticking stops at the slot cap. The controls
      sit folded under one heading, and the "Show all genes" box becomes the
      "All-transcript overview" switch.
    """

    status_message = Signal(str)

    # Slider integer <-> world-micron spot size at GENE_SPOT_SIZE_STEP (0.1 um)
    # granularity, over [GENE_SPOT_SIZE_MIN, GENE_SPOT_SIZE_MAX].
    _SPOT_SLIDER_SCALE = 1.0 / GENE_SPOT_SIZE_STEP
    _SPOT_SLIDER_MIN = int(round(GENE_SPOT_SIZE_MIN / GENE_SPOT_SIZE_STEP))
    _SPOT_SLIDER_MAX = int(round(GENE_SPOT_SIZE_MAX / GENE_SPOT_SIZE_STEP))

    def __init__(
        self,
        close_callback,
        set_gene_visible_callback,
        set_all_genes_callback,
        set_spot_size_callback,
        set_hide_background_callback,
        set_show_controls_callback,
        set_hide_assigned_callback=None,
        set_colour_by_assignment_callback=None,
        set_ordering_callback=None,
        set_genes_visible_callback=None,
        spot_size: float = DEFAULT_GENE_SPOT_SIZE,
        hide_assigned: bool = False,
        hide_background: bool = False,
        show_controls: bool = False,
        colour_by_assignment: bool = False,
        set_assignment_source_callback=None,
        set_overview_callback=None,
        reload_atera_callback=None,
        set_atera_viewport_cap_callback=None,
    ):
        super().__init__()
        self._reload_atera_callback = reload_atera_callback
        self._set_atera_viewport_cap_callback = set_atera_viewport_cap_callback
        self._close_callback = close_callback
        self._set_gene_visible_callback = set_gene_visible_callback
        self._set_all_genes_callback = set_all_genes_callback
        self._set_spot_size_callback = set_spot_size_callback
        self._set_hide_background_callback = set_hide_background_callback
        self._set_hide_assigned_callback = set_hide_assigned_callback
        self._set_colour_by_assignment_callback = set_colour_by_assignment_callback
        self._set_show_controls_callback = set_show_controls_callback
        self._set_ordering_callback = set_ordering_callback
        self._set_genes_visible_callback = set_genes_visible_callback
        self._set_assignment_source_callback = set_assignment_source_callback
        self._set_overview_callback = set_overview_callback

        self._dataset: str | None = None
        self._ordering = "coarse"
        self._suppress = False
        self._mode = GENE_PANEL_MODE_FULL
        self._selection_cap = GENE_SELECTION_SLOT_CAP
        #: Genes ticked in selection mode, in the order they were ticked.
        self._selection_order: list[int] = []

        self._model = GeneListModel(self)
        self._model.check_handler = self._handle_check_request
        self._model.check_toggled.connect(self._on_gene_toggled)
        self._proxy = GeneFilterProxy(self._model, self)
        self._selected_model = GeneSelectionModel(self._model, self)

        self._title = QLabel("Gene Inspector")
        self._status_label = QLabel(
            "Transcripts load automatically. Use “Load transcripts” to rebuild the gene panel."
        )
        self._status_label.setWordWrap(True)
        self.status_message.connect(self._status_label.setText)

        self._close_button = QPushButton("Unload transcripts")
        self._close_button.clicked.connect(self._on_close)
        self._assignment_combo = QComboBox()
        self._assignment_combo.addItem("Native assignments", "native")
        self._assignment_combo.currentIndexChanged.connect(self._on_assignment_source_changed)
        self._assignment_summary = QLabel("")
        self._assignment_summary.setWordWrap(True)

        self._spot_slider = QSlider(Qt.Horizontal)
        self._spot_slider.setRange(self._SPOT_SLIDER_MIN, self._SPOT_SLIDER_MAX)
        self._spot_slider.setValue(self._spot_size_to_slider(spot_size))
        # Only emit (and rebuild) on release; the spin box mirrors the value live
        # while dragging. This avoids an O(points) size re-upload per drag step.
        self._spot_slider.setTracking(False)
        self._spot_slider.valueChanged.connect(self._on_spot_slider_changed)
        self._spot_slider.sliderMoved.connect(self._on_spot_slider_moved)
        # Editable numeric entry: clamps to [MIN, MAX] and rounds to 0.1 um,
        # rejecting out-of-range / non-numeric input.
        self._spot_spin = QDoubleSpinBox()
        self._spot_spin.setRange(GENE_SPOT_SIZE_MIN, GENE_SPOT_SIZE_MAX)
        self._spot_spin.setSingleStep(GENE_SPOT_SIZE_STEP)
        self._spot_spin.setDecimals(1)
        self._spot_spin.setSuffix(" µm")
        self._spot_spin.setKeyboardTracking(False)  # emit only on Enter/focus-out
        self._spot_spin.setValue(float(spot_size))
        self._spot_spin.valueChanged.connect(self._on_spot_spin_changed)

        self._show_all_check = QCheckBox("Show all genes")
        self._show_all_check.setTristate(True)
        self._show_all_check.clicked.connect(self._on_show_all_clicked)
        self._hide_assigned_check = QCheckBox("Hide assigned spots")
        self._hide_assigned_check.setChecked(bool(hide_assigned))
        self._hide_assigned_check.toggled.connect(self._on_hide_assigned_toggled)
        self._hide_bg_check = QCheckBox("Hide unassigned")
        self._hide_bg_check.setChecked(bool(hide_background))
        self._hide_bg_check.toggled.connect(self._on_hide_background_toggled)
        # Short check-box texts: a QCheckBox cannot wrap, and at the panel's
        # 240 px minimum the inspector has ~180 px beside the indicator.
        self._colour_by_assignment_check = QCheckBox("Assignment colours")
        self._colour_by_assignment_check.setToolTip(
            "Colour transcripts by whether they are assigned to a cell or unassigned."
        )
        self._colour_by_assignment_check.setChecked(bool(colour_by_assignment))
        self._colour_by_assignment_check.toggled.connect(self._on_colour_by_assignment_toggled)
        self._show_controls_check = QCheckBox("Show control probes")
        self._show_controls_check.setToolTip("Show the negative-control / blank probe codewords.")
        self._show_controls_check.setChecked(bool(show_controls))
        self._show_controls_check.toggled.connect(self._on_show_controls_toggled)

        # -- Ordering of the gene list (grouped by cell type, or flat A–Z) ----
        self._order_label = QLabel("Order genes by")
        self._order_group = QButtonGroup(self)
        self._order_group.setExclusive(True)
        self._order_coarse_btn = QPushButton("Broad cell type")
        self._order_fine_btn = QPushButton("Fine cell type")
        self._order_alpha_btn = QPushButton("A–Z")
        self._order_buttons = {
            "coarse": self._order_coarse_btn,
            "fine": self._order_fine_btn,
            "alphabetical": self._order_alpha_btn,
        }
        for kind, button in self._order_buttons.items():
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, k=kind: self._on_ordering_clicked(k))
            self._order_group.addButton(button)
        self._order_coarse_btn.setChecked(True)

        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("Filter genes…")
        self._filter_edit.setClearButtonEnabled(True)
        self._filter_edit.textChanged.connect(self._on_filter_text_changed)
        self._filter_edit.returnPressed.connect(self._on_filter_return)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(GENE_FILTER_DEBOUNCE_MS)
        self._filter_timer.timeout.connect(self.flush_filter)

        self._selected_label = QLabel("")
        self._selected_view = _make_gene_list_view()
        self._selected_view.setModel(self._selected_model)
        self._selected_view.setFixedHeight(GENE_LIST_ROW_HEIGHT * GENE_SELECTED_LIST_ROWS + 4)
        self._selected_label.setVisible(False)
        self._selected_view.setVisible(False)

        self._gene_view = _make_gene_list_view()
        self._gene_view.setModel(self._proxy)
        self._gene_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._gene_view.clicked.connect(self._on_view_clicked)

        root = QVBoxLayout()
        # Thin side margins: in the 240 px panel, with napari's stylesheet and
        # the Genes tab's vertical scrollbar, the inspector gets ~215 px and the
        # Atera "Whole-slide sample" combo alone needs ~201 of them.
        root.setContentsMargins(self.SIDE_MARGIN, 8, self.SIDE_MARGIN, 8)
        root.setSpacing(6)
        root.addWidget(self._title)
        root.addWidget(self._close_button)
        self._build_atera_controls()
        root.addWidget(self._atera_box)
        assignment_label = QLabel("Transcript assignment source")
        assignment_label.setWordWrap(True)
        root.addWidget(assignment_label)
        root.addWidget(self._assignment_combo)
        root.addWidget(self._assignment_summary)
        # Label and value on one row, the slider on its own full-width row:
        # side by side at the panel's minimum width they squeezed the spin box
        # until its "0.5 µm" clipped (napari's spin-box style eats ~60 px).
        spot_row = QHBoxLayout()
        spot_row.addWidget(QLabel("Spot size"))
        self._spot_spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        spot_row.addWidget(self._spot_spin, stretch=1)
        root.addLayout(spot_row)
        root.addWidget(self._spot_slider)
        root.addWidget(self._show_all_check)
        root.addWidget(self._hide_assigned_check)
        root.addWidget(self._hide_bg_check)
        root.addWidget(self._colour_by_assignment_check)
        root.addWidget(self._show_controls_check)
        root.addWidget(self._order_label)
        # The order buttons wrap onto a second row on a narrow panel instead of
        # squeezing "Broad cell type" / "Fine cell type" until they clip.
        self._order_row = QWidget()
        order_row = FlowLayout(self._order_row, margin=0, hspacing=6, vspacing=6)
        order_row.addWidget(self._order_coarse_btn)
        order_row.addWidget(self._order_fine_btn)
        order_row.addWidget(self._order_alpha_btn)
        order_policy = self._order_row.sizePolicy()
        order_policy.setHeightForWidth(True)
        order_policy.setVerticalPolicy(QSizePolicy.Minimum)
        self._order_row.setSizePolicy(order_policy)
        root.addWidget(self._order_row)
        root.addWidget(self._filter_edit)
        root.addWidget(self._selected_label)
        root.addWidget(self._selected_view)
        root.addWidget(self._gene_view, stretch=1)
        root.addWidget(self._status_label)
        self.setLayout(root)
        self.setMinimumWidth(max(
            self.MINIMUM_WIDTH,
            self._atera_mode_combo.minimumSizeHint().width() + 2 * self.SIDE_MARGIN,
        ))

    #: Narrower than the control panel's own 240 px minimum: inside the
    #: scrollable Gene inspector tab the vertical scrollbar takes up to ~20 px
    #: of the panel, and the inspector must still fit the rest unclipped.
    MINIMUM_WIDTH = 200
    #: Left/right margin of the inspector's contents (the Genes tab adds none).
    SIDE_MARGIN = 4

    # -- Atera transcript controls -------------------------------------------
    #: mode -> (short item text, item tooltip).  The texts stay short so the
    #: combo never clips at the panel's minimum width.
    _ATERA_MODE_LABELS = {
        ATERA_MODE_FULL: (
            "Whole-slide sample",
            "Stream every file once and keep a nested whole-slide sample of the point budget, "
            "drawn as ordinary per-gene layers (all genes available).",
        ),
        ATERA_MODE_LAZY: (
            "Lazy (density)",
            "A 5 um density image of every gene; only the ticked genes load at full resolution.",
        ),
    }

    @staticmethod
    def _atera_millions_spin(minimum: float, step: float, tooltip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(1)
        spin.setRange(float(minimum), 100000.0)
        spin.setSingleStep(float(step))
        spin.setSuffix(" M")
        spin.setKeyboardTracking(False)
        spin.setAccelerated(True)
        spin.setToolTip(tooltip)
        spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return spin

    def _build_atera_controls(self) -> None:
        """Mode, point budget, all-genes cap and viewport cap for Atera stores (hidden otherwise).

        A form: labels in their own column, fields that grow, the Reload
        button on a full-width row under them and a word-wrapped summary, so
        nothing overlaps or clips at the panel's 240 px minimum width.
        """
        self._atera_box = _WrappingFormBox()
        self._atera_title = QLabel("<b>Atera transcripts</b>")
        self._atera_mode_combo = QComboBox()
        for index, (mode, (label, tooltip)) in enumerate(self._ATERA_MODE_LABELS.items()):
            self._atera_mode_combo.addItem(label, mode)
            self._atera_mode_combo.setItemData(index, tooltip, Qt.ToolTipRole)
        self._atera_mode_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self._atera_mode_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._atera_mode_combo.setToolTip(
            "Whole-slide sample: every gene from a nested sample of the point budget. "
            "Lazy: a density image plus the ticked genes at full resolution. Applied by Reload."
        )
        self._atera_budget_tooltip = (
            "Whole-slide sample size in millions of transcripts. Auto = half the RAM over the "
            "measured bytes per point; a value at or above the store total loads every transcript. "
            "The memory guard clamps any budget. Applied by Reload."
        )
        self._atera_budget_spin = self._atera_millions_spin(0.0, 10.0, self._atera_budget_tooltip)
        self._atera_budget_spin.setSpecialValueText("Auto")
        self._atera_overview_spin = self._atera_millions_spin(
            0.0,
            5.0,
            "Most points the All-transcript overview draws: a nested sub-sample of the loaded "
            "sample, so the all-genes view stays smooth. Ticked genes always draw the whole "
            "sample. Off = draw every loaded point. Applied by Reload.",
        )
        self._atera_overview_spin.setSpecialValueText("Off")
        self._atera_overview_spin.setValue(DEFAULT_ATERA_OVERVIEW_MAX_POINTS / 1e6)
        self._atera_viewport_spin = self._atera_millions_spin(
            0.1, 5.0, "Cap on the transcripts streamed for the visible field at full density (applies at once)."
        )
        self._atera_viewport_spin.setValue(DEFAULT_ATERA_VIEWPORT_MAX_POINTS / 1e6)
        self._atera_viewport_spin.valueChanged.connect(self._on_atera_viewport_changed)
        self._atera_reload_button = QPushButton("Reload transcripts")
        self._atera_reload_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._atera_reload_button.setToolTip("Apply the mode, point budget and all-genes cap.")
        self._atera_reload_button.clicked.connect(self._on_atera_reload_clicked)
        self._atera_note = QLabel("")
        self._atera_note.setWordWrap(True)
        self._atera_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(4)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        # Labels beside the fields when every row fits, above all of them
        # otherwise (set on each resize by the box).
        self._atera_box.set_form(form)
        self._atera_form_labels = {}
        for key, text, field in (
            ("mode", "Mode", self._atera_mode_combo),
            ("budget", "Point budget", self._atera_budget_spin),
            ("overview", "All-genes cap", self._atera_overview_spin),
            ("viewport", "Viewport cap", self._atera_viewport_spin),
        ):
            label = QLabel(text)
            label.setToolTip(field.toolTip())
            label.setBuddy(field)
            self._atera_form_labels[key] = label
            form.addRow(label, field)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._atera_title)
        layout.addLayout(form)
        layout.addWidget(self._atera_reload_button)
        layout.addWidget(self._atera_note)
        self._atera_box.setLayout(layout)
        self._atera_box.setVisible(False)
        self._atera_dataset: str | None = None

    def set_atera_controls(
        self,
        visible: bool,
        *,
        dataset: str | None = None,
        mode: str = ATERA_MODE_FULL,
        budget: int | None = None,
        auto_budget: int = 0,
        total: int = 0,
        loaded: int = 0,
        viewport_cap: int = DEFAULT_ATERA_VIEWPORT_MAX_POINTS,
        overview_cap: int = DEFAULT_ATERA_OVERVIEW_MAX_POINTS,
        overview_points: int | None = None,
        note: str = "",
    ) -> None:
        """Show (with values) or hide the Atera transcript controls."""
        self._atera_box.setVisible(bool(visible))
        if not visible:
            self._atera_dataset = None
            return
        self._atera_dataset = dataset
        spins = (self._atera_budget_spin, self._atera_overview_spin, self._atera_viewport_spin)
        for widget in (self._atera_mode_combo, *spins):
            widget.blockSignals(True)
        try:
            index = self._atera_mode_combo.findData(mode)
            self._atera_mode_combo.setCurrentIndex(max(0, index))
            self._atera_budget_spin.setMaximum(max(100000.0, total / 1e6 + 1.0))
            if budget is None:
                self._atera_budget_spin.setValue(0.0)
            elif int(budget) <= 0:
                self._atera_budget_spin.setValue(round(total / 1e6 + 0.05, 1))
            else:
                self._atera_budget_spin.setValue(round(int(budget) / 1e6, 1))
            # "Auto" stays short inside the box; its value is in the tooltip
            # and the summary line.
            auto_text = f"Auto = {auto_budget / 1e6:,.1f} M (half the RAM over the bytes per point)."
            self._atera_budget_spin.setToolTip(f"{self._atera_budget_tooltip}\n{auto_text}")
            self._atera_form_labels["budget"].setToolTip(self._atera_budget_spin.toolTip())
            self._atera_overview_spin.setValue(max(0.0, round(int(overview_cap) / 1e6, 1)))
            self._atera_viewport_spin.setValue(max(0.1, viewport_cap / 1e6))
        finally:
            for widget in (self._atera_mode_combo, *spins):
                widget.blockSignals(False)
        if mode == ATERA_MODE_FULL:
            parts = [f"{loaded / 1e6:,.1f} M of {total / 1e6:,.1f} M transcripts as points"]
            if overview_points is not None and int(overview_points) < int(loaded):
                parts.append(f"all-genes view {int(overview_points) / 1e6:,.1f} M")
        else:
            parts = [f"{total / 1e6:,.1f} M transcripts; density overview plus ticked genes"]
        parts.append(f"Auto {auto_budget / 1e6:,.1f} M")
        summary = "; ".join(parts) + "."
        # The summary stays a line or two; the budget's derivation lives in
        # the tooltip (and the status bar).  A clamp or out-of-memory note is
        # a warning, so it stays visible.
        warn = any(word in note.lower() for word in ("clamp", "out of memory"))
        self._atera_note.setText(f"{summary} {note}".strip() if warn else summary)
        self._atera_note.setToolTip(note or summary)

    def atera_requested_budget(self) -> int | None:
        """The budget the spin box asks for (``None`` = Auto)."""
        value = float(self._atera_budget_spin.value())
        if value <= 0.0:
            return None
        return int(round(value * 1e6))

    def atera_requested_overview_cap(self) -> int:
        """The all-genes cap the spin box asks for (0 = Off, draw every loaded point)."""
        return max(0, int(round(float(self._atera_overview_spin.value()) * 1e6)))

    def _on_atera_reload_clicked(self) -> None:
        if self._reload_atera_callback is None or self._atera_dataset is None:
            return
        self._reload_atera_callback(
            self._atera_dataset,
            str(self._atera_mode_combo.currentData()),
            self.atera_requested_budget(),
            int(round(float(self._atera_viewport_spin.value()) * 1e6)),
            overview_cap=self.atera_requested_overview_cap(),
        )

    def _on_atera_viewport_changed(self, value: float) -> None:
        if self._set_atera_viewport_cap_callback is None or self._atera_dataset is None:
            return
        self._set_atera_viewport_cap_callback(self._atera_dataset, int(round(float(value) * 1e6)))

    # -- public API ---------------------------------------------------------
    def set_assignment_sources(
        self,
        sources: dict[str, str],
        selected: str,
        summary: str = "",
        *,
        dataset: str | None = None,
    ):
        if dataset is not None:
            self._dataset = dataset
        self._assignment_combo.blockSignals(True)
        try:
            self._assignment_combo.clear()
            for key, label in sources.items():
                self._assignment_combo.addItem(label, key)
            self._assignment_combo.setCurrentIndex(
                max(0, self._assignment_combo.findData(selected))
            )
        finally:
            self._assignment_combo.blockSignals(False)
        self._assignment_summary.setText(summary)
        self._assignment_summary.setToolTip(
            "Not modelled transcripts were excluded from the pciSeq model; "
            "they are distinct from modelled background. The unassigned display "
            "controls include both groups."
        )

    def _on_assignment_source_changed(self, _index):
        if (
            self._dataset is not None
            and self._set_assignment_source_callback is not None
        ):
            self._set_assignment_source_callback(
                self._dataset, self._assignment_combo.currentData()
            )

    def set_status(self, text: str):
        self.status_message.emit(str(text))

    @property
    def dataset(self) -> str | None:
        return self._dataset

    @property
    def panel_mode(self) -> str:
        return self._mode

    @property
    def selection_cap(self) -> int:
        return int(self._selection_cap)

    def clear(self):
        self._suppress = True
        try:
            self._filter_timer.stop()
            self._model.set_rows([], {}, {}, set(), set(), {}, "alphabetical")
            self._proxy.set_accept_mask(np.zeros(0, dtype=bool))
            self._selection_order = []
            self._selected_model.set_genes([])
            self._dataset = None
            self._apply_mode_widgets(GENE_PANEL_MODE_FULL)
            self._show_all_check.setCheckState(Qt.Unchecked)
            self.set_atera_controls(False)
        finally:
            self._suppress = False

    def spot_size(self) -> float:
        return self._slider_to_spot_size(self._spot_slider.value())

    def set_ordering_available(
        self,
        broad_available: bool,
        ordering: str = "coarse",
        fine_available: bool | None = None,
        reference_summary: str = "",
    ):
        """Enable broad/fine independently and expose reference diagnostics."""
        if fine_available is None:  # backwards-compatible single availability flag
            fine_available = broad_available
        self._ordering = str(ordering)
        for kind, button in self._order_buttons.items():
            button.blockSignals(True)
            available = {
                "coarse": bool(broad_available),
                "fine": bool(fine_available),
                "alphabetical": True,
            }[kind]
            button.setEnabled(available)
            button.setChecked(kind == self._ordering)
            button.setToolTip(reference_summary)
            button.blockSignals(False)
        self._order_label.setToolTip(reference_summary)
        self._order_label.setVisible(True)

    def populate(
        self,
        dataset: str,
        layout: list[tuple],
        gene_visuals: dict,
        gene_counts: dict,
        control_genes: set,
        enabled_genes: set,
        labels: dict,
        ordering: str,
        hide_assigned: bool,
        hide_background: bool,
        show_controls: bool,
        spot_size: float,
        colour_by_assignment: bool = False,
        *,
        mode: str = GENE_PANEL_MODE_FULL,
        selection_cap: int = GENE_SELECTION_SLOT_CAP,
        overview: bool = False,
    ):
        """Build the gene rows for ``dataset`` (called on the GUI thread).

        ``layout`` is an ordered list of ``("header", title, rgba)`` and
        ``("gene", name)`` entries. In A–Z (flat) mode there are no headers and
        each row is annotated with its ``labels[name]`` broad/fine text. This is
        one model reset: no per-row widgets are created.
        """
        self._suppress = True
        try:
            self._filter_timer.stop()
            self._dataset = str(dataset)
            self._ordering = str(ordering)
            self._selection_cap = max(1, int(selection_cap))
            self._hide_assigned_check.setChecked(bool(hide_assigned))
            self._hide_bg_check.setChecked(bool(hide_background))
            self._colour_by_assignment_check.setChecked(bool(colour_by_assignment))
            self._show_controls_check.setChecked(bool(show_controls))
            self._set_spot_widgets(float(spot_size))
            self._model.set_rows(
                layout,
                gene_visuals,
                gene_counts,
                control_genes,
                enabled_genes,
                labels,
                ordering,
                panel_mode=mode,
            )
            if mode == GENE_PANEL_MODE_SELECTION:
                # Folded control headings open with the "show controls" box.
                for group in np.flatnonzero(self._model.header_collapsible):
                    self._model.collapsed[int(group)] = not bool(show_controls)
            self._apply_mode_widgets(mode)
            self._selection_order = [
                int(gi) for gi in np.flatnonzero(self._model.checked)
            ] if mode == GENE_PANEL_MODE_SELECTION else []
            self._refresh_selected_list()
            self.flush_filter()
            if mode == GENE_PANEL_MODE_SELECTION:
                self._show_all_check.setCheckState(Qt.Checked if overview else Qt.Unchecked)
                self._filter_edit.setFocus()
            else:
                self._refresh_show_all_state()
        finally:
            self._suppress = False

    # -- accessors (tests and controller) ------------------------------------
    def gene_names(self) -> list[str]:
        return list(self._model.genes)

    def is_gene_checked(self, gene: str) -> bool:
        gi = self._model.gene_index.get(str(gene))
        return gi is not None and bool(self._model.checked[gi])

    def is_gene_row_hidden(self, gene: str) -> bool:
        """True when ``gene``'s row in the main list is filtered out or folded."""
        gi = self._model.gene_index.get(str(gene))
        if gi is None:
            return True
        return not self._proxy.filter_accepts_row(int(self._model.gene_row[gi]))

    def header_titles(self) -> list[str]:
        return list(self._model.header_titles)

    def is_header_hidden(self, title: str) -> bool:
        try:
            group = self._model.header_titles.index(str(title))
        except ValueError:
            return True
        return not self._proxy.filter_accepts_row(int(self._model.header_rows[group]))

    def is_header_collapsed(self, title: str) -> bool:
        try:
            group = self._model.header_titles.index(str(title))
        except ValueError:
            return False
        return bool(self._model.collapsed[group])

    def gene_row_text(self, gene: str) -> str:
        gi = self._model.gene_index.get(str(gene))
        return "" if gi is None else self._model.gene_text[gi]

    def visible_gene_names(self) -> list[str]:
        """Genes whose main-list rows currently pass the filter, in list order."""
        rows = self._proxy._rows
        genes = self._model.row_gene[rows]
        return [self._model.genes[int(gi)] for gi in genes[genes >= 0]]

    def selected_genes(self) -> list[str]:
        """Ticked genes in selection mode, in the order they were ticked."""
        return [self._model.genes[gi] for gi in self._selection_order]

    def set_gene_checked(self, gene: str, on: bool) -> bool:
        """Tick/untick ``gene`` as the user would; returns False when refused."""
        gi = self._model.gene_index.get(str(gene))
        if gi is None:
            return False
        return self._model.request_check(int(gi), bool(on))

    def sync_checked_genes(self, genes) -> None:
        """Make the ticks match ``genes`` exactly, without calling back."""
        wanted = {str(g) for g in genes}
        mask = np.fromiter((g in wanted for g in self._model.genes), dtype=bool, count=len(self._model.genes))
        self._suppress = True
        try:
            self._model.set_checked_mask(mask)
            if self._mode == GENE_PANEL_MODE_SELECTION:
                kept = [gi for gi in self._selection_order if mask[gi]]
                known = set(kept)
                kept.extend(int(gi) for gi in np.flatnonzero(mask) if int(gi) not in known)
                self._selection_order = kept
                self._refresh_selected_list()
            else:
                self._refresh_show_all_state()
        finally:
            self._suppress = False

    def set_gene_visuals(self, visuals: Mapping) -> None:
        """Repaint the marker icons of some genes (one DecorationRole update)."""
        self._model.set_gene_visuals(visuals)

    def refresh_decorations(self) -> None:
        self._model.refresh_decorations()

    def set_overview_checked(self, on: bool) -> None:
        if self._mode != GENE_PANEL_MODE_SELECTION:
            return
        self._show_all_check.blockSignals(True)
        self._show_all_check.setCheckState(Qt.Checked if on else Qt.Unchecked)
        self._show_all_check.blockSignals(False)

    def click_header(self, title: str) -> None:
        """Act as a click on group heading ``title``."""
        try:
            group = self._model.header_titles.index(str(title))
        except ValueError:
            return
        self._on_header_group_clicked(group)

    def flush_filter(self) -> None:
        """Apply the filter box now (skips the debounce)."""
        self._filter_timer.stop()
        self._proxy.set_accept_mask(
            self._model.row_accept_mask(
                self._filter_edit.text(), self._show_controls_check.isChecked()
            )
        )

    # -- helpers ------------------------------------------------------------
    def _apply_mode_widgets(self, mode: str) -> None:
        self._mode = str(mode)
        selection = self._mode == GENE_PANEL_MODE_SELECTION
        self._show_all_check.blockSignals(True)
        if selection:
            self._show_all_check.setTristate(False)
            self._show_all_check.setText("All-transcript overview")
            self._show_all_check.setToolTip(
                "Show every transcript as an overview, independent of the selected genes."
            )
            self._filter_edit.setPlaceholderText(
                "Search genes… (paste a list to match exact names)"
            )
        else:
            self._show_all_check.setTristate(True)
            self._show_all_check.setText("Show all genes")
            self._show_all_check.setToolTip("")
            self._filter_edit.setPlaceholderText("Filter genes…")
        self._show_all_check.blockSignals(False)
        self._selected_label.setVisible(selection)
        self._selected_view.setVisible(selection and bool(self._selection_order))

    def _refresh_selected_list(self) -> None:
        if self._mode != GENE_PANEL_MODE_SELECTION:
            return
        self._selected_model.set_genes(self._selection_order)
        shown_rows = min(len(self._selection_order), GENE_SELECTED_LIST_ROWS)
        self._selected_view.setVisible(shown_rows > 0)
        self._selected_view.setFixedHeight(GENE_LIST_ROW_HEIGHT * max(1, shown_rows) + 4)
        self._selected_label.setText(
            f"Selected ({len(self._selection_order)}/{self._selection_cap})"
        )

    def _spot_size_to_slider(self, um: float) -> int:
        raw = int(round(float(um) * self._SPOT_SLIDER_SCALE))
        return max(self._SPOT_SLIDER_MIN, min(self._SPOT_SLIDER_MAX, raw))

    def _slider_to_spot_size(self, value: int) -> float:
        return round(float(value) / self._SPOT_SLIDER_SCALE, 1)

    def _set_spot_widgets(self, um: float):
        """Set slider + spin box to ``um`` without emitting callbacks."""
        um = round(min(GENE_SPOT_SIZE_MAX, max(GENE_SPOT_SIZE_MIN, float(um))), 1)
        self._spot_slider.blockSignals(True)
        self._spot_spin.blockSignals(True)
        self._spot_slider.setValue(self._spot_size_to_slider(um))
        self._spot_spin.setValue(um)
        self._spot_slider.blockSignals(False)
        self._spot_spin.blockSignals(False)

    def _eligible_mask(self) -> np.ndarray:
        if self._show_controls_check.isChecked():
            return np.ones(len(self._model.genes), dtype=bool)
        return ~self._model.is_control

    def _refresh_show_all_state(self):
        if self._mode == GENE_PANEL_MODE_SELECTION:
            return
        eligible = self._eligible_mask()
        n_eligible = int(np.count_nonzero(eligible))
        checked = int(np.count_nonzero(self._model.checked & eligible))
        self._show_all_check.blockSignals(True)
        if not n_eligible or checked == 0:
            self._show_all_check.setCheckState(Qt.Unchecked)
        elif checked == n_eligible:
            self._show_all_check.setCheckState(Qt.Checked)
        else:
            self._show_all_check.setCheckState(Qt.PartiallyChecked)
        self._show_all_check.blockSignals(False)

    # -- event handlers -----------------------------------------------------
    def _on_close(self):
        if self._dataset is not None:
            self._close_callback(self._dataset)

    def _handle_check_request(self, gene: str, on: bool) -> bool:
        """Refuse a tick that would exceed the selection-mode slot cap."""
        if (
            on
            and self._mode == GENE_PANEL_MODE_SELECTION
            and not self._suppress
            and int(np.count_nonzero(self._model.checked)) >= self._selection_cap
        ):
            self.set_status(
                f"Selection is full ({self._selection_cap}/{self._selection_cap} genes). "
                "Untick a gene before adding another."
            )
            return False
        return True

    def _on_gene_toggled(self, gene: str, on: bool):
        if self._mode == GENE_PANEL_MODE_SELECTION:
            gi = self._model.gene_index[gene]
            if on and gi not in self._selection_order:
                self._selection_order.append(gi)
            elif not on and gi in self._selection_order:
                self._selection_order.remove(gi)
            self._refresh_selected_list()
        if self._suppress or self._dataset is None:
            return
        self._set_gene_visible_callback(self._dataset, gene, bool(on))
        self._refresh_show_all_state()

    def _on_show_all_clicked(self, _checked=None):
        if self._suppress or self._dataset is None:
            return
        if self._mode == GENE_PANEL_MODE_SELECTION:
            on = self._show_all_check.checkState() == Qt.Checked
            if self._set_overview_callback is not None:
                self._set_overview_callback(self._dataset, bool(on))
            else:
                self.set_status("The all-transcript overview is not available for this dataset.")
                self.set_overview_checked(False)
            return
        # A click on a tri-state box cycles to fully on unless already fully on.
        turn_on = self._show_all_check.checkState() != Qt.Unchecked
        self._suppress = True
        try:
            self._model.set_checked(np.flatnonzero(self._eligible_mask()), turn_on)
        finally:
            self._suppress = False
        self._refresh_show_all_state()
        self._set_all_genes_callback(self._dataset, turn_on)

    def _on_hide_background_toggled(self, on: bool):
        if self._suppress or self._dataset is None:
            return
        self._set_hide_background_callback(self._dataset, bool(on))

    def _on_hide_assigned_toggled(self, on: bool):
        if self._suppress or self._dataset is None:
            return
        if self._set_hide_assigned_callback is not None:
            self._set_hide_assigned_callback(self._dataset, bool(on))

    def _on_colour_by_assignment_toggled(self, on: bool):
        if self._suppress or self._dataset is None:
            return
        if self._set_colour_by_assignment_callback is not None:
            self._set_colour_by_assignment_callback(self._dataset, bool(on))

    def _on_show_controls_toggled(self, on: bool):
        for group in np.flatnonzero(self._model.header_collapsible):
            self._model.set_collapsed(int(group), not bool(on))
        self.flush_filter()
        self._refresh_show_all_state()
        if self._suppress or self._dataset is None:
            return
        self._set_show_controls_callback(self._dataset, bool(on))

    def _on_ordering_clicked(self, kind: str):
        if kind == self._ordering:
            return
        self._ordering = str(kind)
        if self._suppress or self._dataset is None or self._set_ordering_callback is None:
            return
        self._set_ordering_callback(self._dataset, str(kind))

    def _on_view_clicked(self, index):
        if not index.isValid() or not index.data(_GENE_IS_HEADER_ROLE):
            return
        title = index.data(_GENE_HEADER_TITLE_ROLE)
        try:
            group = self._model.header_titles.index(str(title))
        except ValueError:
            return
        self._on_header_group_clicked(group)

    def _visible_group_genes(self, group: int) -> np.ndarray:
        members = self._model.group_genes[int(group)]
        if members.size == 0:
            return members
        accept = self._proxy._accept
        if len(accept) != len(self._model.row_is_header):
            return members[:0]
        return members[accept[self._model.gene_row[members]]]

    def _on_header_group_clicked(self, group: int):
        """Toggle every currently-visible gene under a heading at once.

        A foldable control heading (selection mode) opens or folds instead.
        """
        if self._model.header_collapsible[int(group)]:
            # Folding follows the "show controls" box so both stay in step.
            self._show_controls_check.setChecked(not self._show_controls_check.isChecked())
            return
        if self._suppress or self._dataset is None or self._set_genes_visible_callback is None:
            return
        visible = self._visible_group_genes(group)
        if visible.size == 0:
            return
        self._bulk_toggle(visible)

    def _bulk_toggle(self, gene_indices: np.ndarray) -> None:
        # If any visible gene is off, turn the group on; otherwise turn it all off.
        turn_on = not bool(np.all(self._model.checked[gene_indices]))
        if turn_on and self._mode == GENE_PANEL_MODE_SELECTION:
            would_be = int(np.count_nonzero(self._model.checked)) + int(
                np.count_nonzero(~self._model.checked[gene_indices])
            )
            if would_be > self._selection_cap:
                self.set_status(
                    f"Selecting these {gene_indices.size:,} genes would exceed the "
                    f"{self._selection_cap}-gene selection limit; narrow the search "
                    "or tick genes individually."
                )
                return
        changed = gene_indices[self._model.checked[gene_indices] != turn_on]
        self._suppress = True
        try:
            self._model.set_checked(gene_indices, turn_on)
            if self._mode == GENE_PANEL_MODE_SELECTION:
                if turn_on:
                    self._selection_order.extend(int(gi) for gi in changed)
                else:
                    drop = {int(gi) for gi in gene_indices}
                    self._selection_order = [gi for gi in self._selection_order if gi not in drop]
                self._refresh_selected_list()
        finally:
            self._suppress = False
        self._refresh_show_all_state()
        genes = [self._model.genes[int(gi)] for gi in gene_indices]
        if self._set_genes_visible_callback is not None:
            self._set_genes_visible_callback(self._dataset, genes, turn_on)

    def _on_filter_text_changed(self, _text: str):
        if len(self._model.row_is_header) > GENE_FILTER_DEBOUNCE_ROWS:
            self._filter_timer.start()
        else:
            self.flush_filter()

    def _on_filter_return(self):
        """Enter selects the matching genes in selection mode (within the cap)."""
        self.flush_filter()
        if self._mode != GENE_PANEL_MODE_SELECTION or self._dataset is None:
            return
        if not self._filter_edit.text().strip():
            return
        rows = self._proxy._rows
        genes = self._model.row_gene[rows]
        genes = genes[genes >= 0]
        genes = genes[~self._model.is_control[genes] | self._show_controls_check.isChecked()]
        if genes.size == 0:
            self.set_status("No gene matches the search.")
            return
        off = genes[~self._model.checked[genes]]
        if off.size == 0:
            return
        self._bulk_toggle(off)

    def _emit_spot_size(self, um: float):
        self._set_spot_widgets(um)
        if self._suppress or self._dataset is None:
            return
        self._set_spot_size_callback(self._dataset, round(float(um), 1))

    def _on_spot_slider_changed(self, value: int):
        # Fires on release (tracking off) or programmatic setValue.
        self._emit_spot_size(self._slider_to_spot_size(value))

    def _on_spot_slider_moved(self, value: int):
        # Live mirror into the spin box while dragging (no callback).
        self._spot_spin.blockSignals(True)
        self._spot_spin.setValue(self._slider_to_spot_size(value))
        self._spot_spin.blockSignals(False)

    def _on_spot_spin_changed(self, um: float):
        self._emit_spot_size(float(um))


class CellTypeWidget(QWidget):
    """Right-dock panel that fills segmentation masks by broad/fine cell type.

    Mirrors :class:`GeneInspectorWidget`: a grouped, ticked list (each cell type
    with a colour swatch, fine subtypes grouped under their broad class) plus a
    cell-type level dropdown, a cell-type *source* dropdown (which clustering fills
    which masks -- ProSeg reseg/in-mask, Cellpose, or the original segmentation),
    and a mask opacity slider. Toggling a type shows/hides those cells; the
    controller recolours the labels layer.
    """

    status_message = Signal(str)

    def __init__(
        self,
        close_callback,
        set_segmentation_callback,
        set_kind_callback,
        set_type_visible_callback,
        set_types_visible_callback,
        set_all_types_callback,
        set_opacity_callback,
        opacity: float = 0.95,
        set_bootstrap_callback=None,
    ):
        super().__init__()
        self._close_callback = close_callback
        self._set_segmentation_callback = set_segmentation_callback
        self._set_kind_callback = set_kind_callback
        self._set_type_visible_callback = set_type_visible_callback
        self._set_types_visible_callback = set_types_visible_callback
        self._set_all_types_callback = set_all_types_callback
        self._set_opacity_callback = set_opacity_callback
        from .prediction_controls import BootstrapFilterWidget
        self.bootstrap_filter = BootstrapFilterWidget(
            lambda value: set_bootstrap_callback(self._dataset, value)
            if set_bootstrap_callback is not None and self._dataset is not None else None
        )

        self._dataset: str | None = None
        self._checkboxes: dict[str, QCheckBox] = {}
        self._items: dict[str, QListWidgetItem] = {}
        self._headers: list[tuple[QListWidgetItem, str, list[str]]] = []
        # Selecting a level triggers mask colouring; start without a selection.
        self._kind = ""
        self._segmentation = "proseg"
        self._suppress = False

        self._title = QLabel("Cell type labels")
        self._status_label = QLabel(
            "Fills cell masks by their stored cell-type annotation. "
            "Choose a segmentation and level below."
        )
        self._status_label.setWordWrap(True)
        self.status_message.connect(self._status_label.setText)

        # Compact selectors leave the remaining dock height for cell types.
        self._seg_label = QLabel("Cell type source")
        self._seg_combo = QComboBox()
        for source in CELL_TYPE_SOURCES:
            self._seg_combo.addItem(source.label, source.key)
        self._seg_combo.setCurrentIndex(self._seg_combo.findData(self._segmentation))
        self._seg_combo.activated.connect(
            lambda index: self._on_segmentation_clicked(self._seg_combo.itemData(index))
        )

        self._level_label = QLabel("Colour by")
        self._level_combo = QComboBox()
        self._level_combo.setPlaceholderText("Choose cell type level…")
        self._level_combo.activated.connect(
            lambda index: self._on_kind_clicked(self._level_combo.itemData(index))
        )

        # -- Mask opacity (0-100 % -> 0..1) -----------------------------------
        self._opacity_slider = QSlider(Qt.Horizontal)
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setValue(int(round(float(opacity) * 100)))
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self._opacity_value = QLabel(f"{int(round(float(opacity) * 100))}%")

        self._show_all_check = QCheckBox("Show all cell types")
        self._show_all_check.setTristate(True)
        self._show_all_check.clicked.connect(self._on_show_all_clicked)

        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("Filter cell types…")
        self._filter_edit.textChanged.connect(self._apply_filter)

        self._type_list = QListWidget()
        self._type_list.setSelectionMode(QAbstractItemView.NoSelection)
        self._type_list.setUniformItemSizes(False)
        self._type_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        root = QVBoxLayout()
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        root.addWidget(self._title)
        root.addWidget(self._seg_label)
        root.addWidget(self._seg_combo)
        root.addWidget(self._level_label)
        root.addWidget(self._level_combo)
        root.addWidget(self.bootstrap_filter)
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("Mask opacity"))
        opacity_row.addWidget(self._opacity_slider)
        opacity_row.addWidget(self._opacity_value)
        root.addLayout(opacity_row)
        root.addWidget(self._show_all_check)
        root.addWidget(self._filter_edit)
        root.addWidget(self._type_list, stretch=1)
        root.addWidget(self._status_label)
        self.setLayout(root)
        self.setMinimumWidth(240)
        self.set_levels_available({})

    # -- public API ---------------------------------------------------------
    def set_status(self, text: str):
        self.status_message.emit(str(text))

    @property
    def dataset(self) -> str | None:
        return self._dataset

    def opacity(self) -> float:
        return round(self._opacity_slider.value() / 100.0, 2)

    def set_dataset(self, dataset: str | None):
        """Point the panel at ``dataset`` and clear its rows (no level active)."""
        self._suppress = True
        try:
            self._type_list.clear()
            self._checkboxes.clear()
            self._items.clear()
            self._headers = []
            self._dataset = None if dataset is None else str(dataset)
            self._kind = ""
            self._show_all_check.setCheckState(Qt.Unchecked)
            self._level_combo.setCurrentIndex(-1)
        finally:
            self._suppress = False

    def set_segmentation_available(self, available: dict[str, bool]):
        """Offer stored sources, retaining the current selection when available."""
        if not available.get(self._segmentation, False):
            self._segmentation = next((s for s, ok in available.items() if ok), self._segmentation)
        self._seg_combo.clear()
        for source in CELL_TYPE_SOURCES:
            if available.get(source.key, False):
                self._seg_combo.addItem(source.label, source.key)
        self._seg_combo.setCurrentIndex(self._seg_combo.findData(self._segmentation))
        self._seg_combo.setEnabled(self._seg_combo.count() > 0)

    def set_source_tooltip(self, text: str):
        """Explain on the source selector why some sources are not offered."""
        self._seg_combo.setToolTip(str(text))
        self._seg_label.setToolTip(str(text))

    def set_levels_available(self, levels: dict[str, str]):
        """Offer levels present in this source (or either member of a pair)."""
        self._level_combo.clear()
        for key, label in levels.items():
            self._level_combo.addItem(label, key)
        if self._kind not in levels:
            self._kind = ""
        self._level_combo.setCurrentIndex(self._level_combo.findData(self._kind))
        self._level_combo.setEnabled(self._level_combo.count() > 0)

    def clear(self):
        self._suppress = True
        try:
            self._type_list.clear()
            self._checkboxes.clear()
            self._items.clear()
            self._headers = []
            self._dataset = None
            self._show_all_check.setCheckState(Qt.Unchecked)
        finally:
            self._suppress = False

    def populate(
        self,
        dataset: str,
        layout: list[tuple],
        colors: dict,
        counts: dict,
        enabled: set,
        segmentation: str,
        kind: str,
        opacity: float,
    ):
        """Build the cell-type rows for ``dataset`` (called on the GUI thread).

        ``layout`` is an ordered list of ``("header", title, rgba)`` and
        ``("type", label)`` entries -- the same convention the gene inspector
        uses, so fine subtypes render grouped under their broad class heading.
        """
        self._suppress = True
        try:
            self._type_list.clear()
            self._checkboxes.clear()
            self._items.clear()
            self._headers = []
            self._dataset = str(dataset)
            self._kind = str(kind)
            self._segmentation = str(segmentation)
            self._set_opacity_widgets(float(opacity))
            self._seg_combo.setCurrentIndex(self._seg_combo.findData(self._segmentation))
            self._level_combo.setCurrentIndex(self._level_combo.findData(self._kind))

            pending_header: tuple | None = None
            header_types: list[str] = []

            def _finalize_header():
                if pending_header is None:
                    return
                item, widget, title = pending_header
                types = list(header_types)
                self._headers.append((item, title, types))
                widget.clicked.connect(lambda ts=types: self._on_header_clicked(ts))

            for entry in layout:
                if entry[0] == "header":
                    _finalize_header()
                    _, title, rgba = entry
                    item = QListWidgetItem()
                    item.setFlags(Qt.NoItemFlags)
                    widget = self._make_header_widget(str(title), rgba)
                    hint = widget.sizeHint()
                    item.setSizeHint(QSize(hint.width(), hint.height() + 14))
                    self._type_list.addItem(item)
                    self._type_list.setItemWidget(item, widget)
                    pending_header = (item, widget, str(title))
                    header_types = []
                    continue

                label = str(entry[1])
                rgba = colors.get(label, (1.0, 1.0, 1.0, 1.0))
                count = int(counts.get(label, 0))
                text = f"{label}    ({count:,})" if count else str(label)
                check = QCheckBox(text)
                check.setIcon(QIcon(make_gene_marker_pixmap(rgba, "disc", px=22)))
                check.setChecked(label in enabled)
                check.toggled.connect(lambda on, t=label: self._on_type_toggled(t, on))
                item = QListWidgetItem()
                item.setSizeHint(check.sizeHint())
                self._type_list.addItem(item)
                self._type_list.setItemWidget(item, check)
                self._checkboxes[label] = check
                self._items[label] = item
                header_types.append(label)

            _finalize_header()
            self._refresh_row_visibility()
            self._refresh_show_all_state()
        finally:
            self._suppress = False

    def _make_header_widget(self, title: str, rgba) -> QLabel:
        """A clickable, bold group heading tinted by the broad class colour."""
        label = _GroupHeaderLabel(title)
        label.setCursor(Qt.PointingHandCursor)
        label.setToolTip("Click to show / hide all cell types in this group")
        r, g, b = (int(round(255 * float(c))) for c in (rgba[:3] if rgba else (0.6, 0.6, 0.6)))
        label.setStyleSheet(
            "QLabel { font-weight: bold; font-size: 13pt; color: #f0f0f0; margin-top: 6px;"
            f" padding: 4px 4px 4px 8px; border-left: 7px solid rgb({r}, {g}, {b}); }}"
            "QLabel:hover { color: #ffffff; background: rgba(255, 255, 255, 20); }"
        )
        return label

    # -- helpers ------------------------------------------------------------
    def _set_opacity_widgets(self, opacity: float):
        pct = int(round(min(1.0, max(0.0, float(opacity))) * 100))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(pct)
        self._opacity_slider.blockSignals(False)
        self._opacity_value.setText(f"{pct}%")

    def _refresh_row_visibility(self):
        needle = self._filter_edit.text().strip().lower()
        for label, item in self._items.items():
            item.setHidden(bool(needle) and needle not in label.lower())
        for header_item, _title, types in self._headers:
            any_visible = any(
                t in self._items and not self._items[t].isHidden() for t in types
            )
            header_item.setHidden(not any_visible)

    def _refresh_show_all_state(self):
        labels = list(self._checkboxes)
        checked = sum(1 for t in labels if self._checkboxes[t].isChecked())
        self._show_all_check.blockSignals(True)
        if not labels or checked == 0:
            self._show_all_check.setCheckState(Qt.Unchecked)
        elif checked == len(labels):
            self._show_all_check.setCheckState(Qt.Checked)
        else:
            self._show_all_check.setCheckState(Qt.PartiallyChecked)
        self._show_all_check.blockSignals(False)

    # -- event handlers -----------------------------------------------------
    def _on_close(self):
        if self._dataset is not None:
            self._close_callback(self._dataset)

    def _on_segmentation_clicked(self, seg: str):
        if seg == self._segmentation:
            return
        self._segmentation = str(seg)
        if self._suppress or self._dataset is None:
            return
        self._set_segmentation_callback(self._dataset, str(seg))

    def _on_kind_clicked(self, kind: str):
        self._level_combo.setCurrentIndex(self._level_combo.findData(kind))
        if kind == self._kind:
            return
        self._kind = str(kind)
        if self._suppress or self._dataset is None:
            return
        self._set_kind_callback(self._dataset, str(kind))

    def _on_type_toggled(self, label: str, on: bool):
        if self._suppress or self._dataset is None:
            return
        self._set_type_visible_callback(self._dataset, label, bool(on))
        self._refresh_show_all_state()

    def _on_show_all_clicked(self, _checked=None):
        if self._suppress or self._dataset is None:
            return
        turn_on = self._show_all_check.checkState() != Qt.Unchecked
        self._suppress = True
        try:
            for label in self._checkboxes:
                self._checkboxes[label].setChecked(turn_on)
        finally:
            self._suppress = False
        self._refresh_show_all_state()
        self._set_all_types_callback(self._dataset, turn_on)

    def _on_header_clicked(self, types: list[str]):
        if self._suppress or self._dataset is None:
            return
        visible = [
            t for t in types
            if t in self._checkboxes and t in self._items and not self._items[t].isHidden()
        ]
        if not visible:
            return
        turn_on = not all(self._checkboxes[t].isChecked() for t in visible)
        self._suppress = True
        try:
            for t in visible:
                self._checkboxes[t].setChecked(turn_on)
        finally:
            self._suppress = False
        self._refresh_show_all_state()
        self._set_types_visible_callback(self._dataset, visible, turn_on)

    def _on_opacity_changed(self, value: int):
        self._opacity_value.setText(f"{int(value)}%")
        if self._suppress or self._dataset is None:
            return
        self._set_opacity_callback(self._dataset, round(value / 100.0, 2))

    def _apply_filter(self, _text: str):
        self._refresh_row_visibility()


class CellInfoPieChart(QWidget):
    """Pie chart of a cell's transcripts, one slice per gene.

    Each slice is drawn in the gene's transcript colour darkened a shade, with
    the gene's marker glyph placed just inside the slice's outer edge.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._slices: list[dict] = []
        #: Slices narrower than this (degrees) get no glyph; 0 draws every glyph.
        self._min_glyph_deg = 0.0
        self.setMinimumSize(150, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_slices(self, slices: list[dict], min_glyph_deg: float = 0.0):
        """``slices``: list of ``{count, rgba, glyph}`` (highest count first).

        A slice may carry a ``label`` (the capped pie's 'Other' share), drawn
        inside it; ``min_glyph_deg`` skips the glyphs of thinner slices.
        """
        self._slices = list(slices or [])
        self._min_glyph_deg = float(min_glyph_deg)
        self.update()

    def sizeHint(self):  # noqa: N802 (Qt override)
        return QSize(180, 180)

    def paintEvent(self, _event):  # noqa: N802 (Qt override)
        total = sum(max(0, int(s.get("count", 0))) for s in self._slices)
        if total <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        side = min(self.width(), self.height()) - 12
        if side <= 0:
            painter.end()
            return
        left = (self.width() - side) / 2.0
        top = (self.height() - side) / 2.0
        rect = QRectF(left, top, side, side)
        cx, cy = rect.center().x(), rect.center().y()
        radius = side / 2.0

        start_deg = 90.0  # start at 12 o'clock, sweep clockwise
        glyph_font = QFont()
        glyph_font.setPointSizeF(max(7.0, side * 0.055))
        painter.setFont(glyph_font)
        for entry in self._slices:
            count = max(0, int(entry.get("count", 0)))
            if count <= 0:
                continue
            span_deg = 360.0 * count / total
            rgba = entry.get("rgba", (0.6, 0.6, 0.6, 1.0))
            color = QColor.fromRgbF(
                float(rgba[0]), float(rgba[1]), float(rgba[2]),
                float(rgba[3]) if len(rgba) >= 4 else 1.0,
            )
            painter.setBrush(QBrush(color))
            painter.setPen(QPen(QColor(20, 20, 20), 1))
            painter.drawPie(rect, int(round(start_deg * 16)), int(round(-span_deg * 16)))

            label = str(entry.get("label", ""))
            if label and span_deg >= 30.0:
                mid_rad = np.deg2rad(start_deg - span_deg / 2.0)
                lx = cx + np.cos(mid_rad) * radius * 0.5
                ly = cy - np.sin(mid_rad) * radius * 0.5
                label_font = QFont(glyph_font)
                label_font.setBold(True)
                painter.setFont(label_font)
                painter.setPen(QPen(QColor(255, 255, 255)))
                painter.drawText(QRectF(lx - 40, ly - 16, 80, 32), Qt.AlignCenter, label)
                painter.setFont(glyph_font)
            glyph = str(entry.get("glyph", ""))
            if glyph and span_deg >= self._min_glyph_deg:
                mid_deg = start_deg - span_deg / 2.0
                mid_rad = np.deg2rad(mid_deg)
                gx = cx + np.cos(mid_rad) * radius * 0.72
                gy = cy - np.sin(mid_rad) * radius * 0.72
                painter.setPen(QPen(QColor(255, 255, 255)))
                painter.drawText(
                    QRectF(gx - 12, gy - 12, 24, 24),
                    Qt.AlignCenter,
                    glyph,
                )
            start_deg -= span_deg
        painter.end()


def _cell_summary_html(cell: dict) -> str:
    area_um2 = cell.get("area")
    area_text = f"{area_um2:,.1f} µm²" if area_um2 is not None else "n/a"
    total_label = str(cell.get("total_label") or "Total transcripts")
    lines = [
        f"<b>{html.escape(total_label)}:</b> {int(cell.get('total', 0)):,}",
        f"<b>Area:</b> {area_text}",
    ]
    for prediction in cell.get("bootstrap_predictions", []):
        lines.append(f"<b>{html.escape(prediction['level'])}:</b> {html.escape(prediction['name'])}")
        support = prediction.get("bootstrap")
        if support is not None:
            lines.append(f"<b>Bootstrap support:</b> {support:.1%}")
        aggregate = prediction.get("aggregate_bootstrap")
        if aggregate is not None:
            lines.append(f"<b>Bootstrap support along hierarchy:</b> {aggregate:.1%}")
        lines.append(f"<b>Acceptance status:</b> {html.escape(prediction['status'])}")
        candidates = prediction.get("candidates", [])
        if candidates:
            lines.append("<b>Saved candidates (bootstrap support):</b>")
            for rank, candidate in enumerate(candidates, start=1):
                lines.append(f"&nbsp;&nbsp;{rank}. {html.escape(candidate['name'])}: {candidate['bootstrap']:.1%}")
        if prediction.get("conditional"):
            lines.append("<i>Subclass alternatives are within the selected parent class.</i>")
    if cell.get("bootstrap_predictions"):
        lines.append("<i>Bootstrap support is stability, not biological probability.</i>")
    if cell.get("control_total") is not None:
        lines.append(
            f"<b>Control features:</b> {int(cell['control_total']):,}"
            + (f" ({int(cell['control_features']):,} features)"
               if cell.get("control_features") is not None else "")
        )
    if cell.get("transcripts_loading"):
        lines.append("<i>Reading the assigned transcripts…</i>")
    elif cell.get("transcript_note"):
        lines.append(f"<i>{html.escape(str(cell['transcript_note']))}</i>")
    coords = cell.get("coords_yx")
    n_links = 0 if coords is None else len(coords)
    if cell.get("wta_caps") and n_links > CELL_LINKS_MAX_PER_CELL:
        lines.append(f"<i>Links drawn: {CELL_LINKS_MAX_PER_CELL:,} of {n_links:,} (evenly spaced)</i>")
    if cell.get("annotation_method") == "pciseq":
        probability = cell.get("pciseq_probability")
        if probability is not None and np.isfinite(probability):
            lines.append(f"<b>pciSeq probability:</b> {probability:.1%}")
        if cell.get("pciseq_status"):
            lines.append(f"<b>pciSeq status:</b> {html.escape(str(cell['pciseq_status']))}")
    if cell.get("loading"):
        lines.append("<i>Loading transcript and image statistics…</i>")
        return "<br>".join(lines)
    intensity_rows = cell.get("intensities") or []
    if cell.get("intensities_loading"):
        lines.append("<i>Loading image statistics…</i>")
    elif intensity_rows:
        lines.append("<b>Mean intensity:</b>")
        if cell.get("cellpose_cell_id") is not None:
            source = str(cell.get("intensity_cell_label") or "Cellpose cell")
            lines.append(f"{html.escape(source)}: {html.escape(str(cell['cellpose_cell_id']))}")
        for channel, value in intensity_rows:
            value_text = f"{value:,.1f}" if value is not None else "n/a"
            lines.append(f"&nbsp;&nbsp;{html.escape(str(channel))}: {value_text}")
    elif cell.get("intensities_failed"):
        lines.append("<b>Mean intensity:</b> image statistics could not be computed")
    else:
        lines.append("<b>Mean intensity:</b> no image channels loaded")
    return "<br>".join(lines)


def _cell_wta_capped(cell: dict) -> bool:
    """WTA-scale caps apply only to cells a lazy-transcript platform (ATERA)
    produced; MERSCOPE/XENIUM cells keep one slice per gene and every link."""
    return bool(cell.get("wta_caps"))


def _cell_pie_slices(rows: list[dict], max_slices: int | None = None) -> list[dict]:
    """Pie slices of ``rows`` (highest count first): one per gene, or with
    ``max_slices`` the top ``max_slices`` plus one neutral 'Other' slice."""
    if max_slices is None:
        max_slices = len(rows)
    slices = [
        {"count": row.get("count", 0), "glyph": row.get("glyph", ""),
         "rgba": darken_rgba(row.get("rgba", (.6, .6, .6, 1.)), CELL_PIE_SLICE_DARKEN)}
        for row in rows[:max_slices]
    ]
    rest = rows[max_slices:]
    if rest:
        slices.append({
            "count": int(sum(int(row.get("count", 0)) for row in rest)),
            "glyph": "",
            "rgba": CELL_OTHER_SLICE_RGBA,
            "other_genes": len(rest),
        })
        total = sum(max(0, int(s["count"])) for s in slices)
        if total > 0:
            slices[-1]["label"] = f"Other\n{slices[-1]['count'] / total:.1%}"
    return slices


def _cell_pie_legend_rows(rows: list[dict], max_rows: int = CELL_PIE_LEGEND_ROWS) -> list[dict]:
    """Ranked legend of a capped cell's top ``max_rows`` genes plus 'Other'.

    Each row: ``label``, ``count``, ``share`` (of all the cell's gene
    transcripts), ``glyph``, ``rgba`` (the gene layer's colour, for the glyph)
    and ``bar_rgba`` (its pie-slice colour).  The last row aggregates every gene
    beyond ``max_rows`` as ``Other (k genes)``.
    """
    total = sum(max(0, int(row.get("count", 0))) for row in rows)
    if total <= 0:
        return []
    legend = []
    for row in rows[:max_rows]:
        rgba = tuple(row.get("rgba", (.6, .6, .6, 1.)))
        count = max(0, int(row.get("count", 0)))
        legend.append({
            "label": str(row.get("gene", "")),
            "count": count,
            "share": count / total,
            "glyph": str(row.get("glyph", "")),
            "rgba": rgba,
            "bar_rgba": darken_rgba(rgba, CELL_PIE_SLICE_DARKEN),
        })
    rest = rows[max_rows:]
    if rest:
        count = sum(max(0, int(row.get("count", 0))) for row in rest)
        legend.append({
            "label": f"Other ({len(rest):,} genes)",
            "count": count,
            "share": count / total,
            "glyph": "",
            "rgba": CELL_OTHER_SLICE_RGBA,
            "bar_rgba": CELL_OTHER_SLICE_RGBA,
            "other_genes": len(rest),
        })
    return legend


class CellInfoPieLegend(QWidget):
    """Ranked horizontal bars of a capped (WTA) cell's top genes.

    One row per gene: its glyph in the gene layer's colour, the gene name, a
    bar as long as its share relative to the top row (in the pie-slice colour)
    and ``count · share``.  The final row is the 'Other (k genes)' share.
    """

    ROW_HEIGHT = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CellPieLegend")
        self._rows: list[dict] = []
        self.setFixedWidth(270)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_rows(self, rows: list[dict]):
        self._rows = list(rows or [])
        self.setFixedHeight(max(1, len(self._rows)) * self.ROW_HEIGHT + 4)
        self.update()

    def rows(self) -> list[dict]:
        return list(self._rows)

    @staticmethod
    def _qcolor(rgba) -> QColor:
        return QColor.fromRgbF(float(rgba[0]), float(rgba[1]), float(rgba[2]),
                               float(rgba[3]) if len(rgba) >= 4 else 1.0)

    def legend_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(8.5)
        return font

    def layout_columns(self) -> dict:
        """Pixel columns: glyph, name, bar and value (shared with the tests).

        The value column is as wide as the widest ``count · share`` text, so
        large counts never run into the bars.
        """
        width = self.width()
        metrics = QFontMetricsF(self.legend_font())
        value_w = max([60.0, *(metrics.horizontalAdvance(self.value_text(r)) + 2 for r in self._rows)])
        value_x0 = width - value_w
        return {"glyph": (0, 14), "name": (16, 82), "bar": (84, max(90.0, value_x0 - 4)),
                "value": (value_x0, width)}

    def value_text(self, row: dict) -> str:
        return f"{int(row['count']):,} · {row['share']:.1%}"

    def paintEvent(self, _event):  # noqa: N802 (Qt override)
        if not self._rows:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        font = self.legend_font()
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        cols = self.layout_columns()
        top_share = max(row["share"] for row in self._rows[:-1] or self._rows) or 1.0
        for index, row in enumerate(self._rows):
            y = 2 + index * self.ROW_HEIGHT
            h = self.ROW_HEIGHT
            if row.get("glyph"):
                painter.setPen(QPen(self._qcolor(row["rgba"])))
                painter.drawText(QRectF(cols["glyph"][0], y, cols["glyph"][1], h),
                                 Qt.AlignCenter, row["glyph"])
            other = "other_genes" in row
            painter.setPen(QPen(QColor(154, 164, 178) if other else QColor(230, 235, 242)))
            # The 'Other (k genes)' row has no bar: its name may use that room.
            name_w = (cols["bar"][1] if other else cols["name"][1]) - cols["name"][0]
            painter.drawText(QRectF(cols["name"][0], y, name_w, h), Qt.AlignVCenter | Qt.AlignLeft,
                             metrics.elidedText(row["label"], Qt.ElideRight, name_w))
            bar_x0, bar_x1 = cols["bar"]
            if not other:
                length = max(1.0, (bar_x1 - bar_x0) * min(1.0, row["share"] / top_share))
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(self._qcolor(row["bar_rgba"])))
                painter.drawRect(QRectF(bar_x0, y + 3, length, h - 6))
            painter.setPen(QPen(QColor(154, 164, 178)))
            painter.drawText(QRectF(cols["value"][0], y, cols["value"][1] - cols["value"][0], h),
                             Qt.AlignVCenter | Qt.AlignRight, self.value_text(row))
        painter.end()


def _cell_gene_list_html(cell: dict, max_rows: int | None = None) -> str:
    if cell.get("inspection_error"):
        return "<i>Transcript data could not be loaded</i>"
    if cell.get("loading"):
        return "<i>Loading…</i>"
    lines = []
    rows = list(cell.get("gene_rows", []))
    if max_rows is None:
        max_rows = CELL_GENE_LIST_MAX_ROWS if _cell_wta_capped(cell) else len(rows)
    hidden = rows[max_rows:]
    rows = rows[:max_rows]
    for row in rows:
        rgba = row.get("rgba", (1.0, 1.0, 1.0, 1.0))
        rgb = tuple(max(0, min(255, int(round(float(v) * 255)))) for v in rgba[:3])
        color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
        glyph = html.escape(str(row.get("glyph", "")))
        gene = html.escape(str(row.get("gene", "")))
        count = int(row.get("count", 0))
        lines.append(
            f"<div style='margin:2px 0;'>"
            f"<span style='color:{color}; font-size:13pt;'>{glyph}</span> "
            f"<b>{gene}</b> "
            f"<span style='color:#9aa4b2;'>{count:,}</span></div>"
        )
    if hidden:
        lines.append(_cell_gene_list_footer_html(hidden))
    return "".join(lines) or "<i>No transcripts assigned</i>"


def _cell_gene_list_footer_html(hidden: list[dict]) -> str:
    """The capped (WTA) list's 'N more genes' footer, on two short lines so it
    fits the gene column's width instead of forcing a horizontal scrollbar."""
    return (
        f"<div style='margin:4px 0; color:#9aa4b2;'><i>{len(hidden):,} more genes<br>"
        f"({sum(int(r.get('count', 0)) for r in hidden):,} transcripts)</i></div>"
    )


def _rgba_css_color(rgba, fallback: str = "#9aa4b2") -> str:
    """Return an opaque CSS rgb colour from a normalized RGBA sequence."""
    try:
        rgb = tuple(
            max(0, min(255, int(round(float(value) * 255))))
            for value in tuple(rgba)[:3]
        )
    except Exception:
        return str(fallback)
    if len(rgb) != 3:
        return str(fallback)
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


class _CellPanel(QWidget):
    """Persistent selected-cell widgets, updated without creating windows."""

    def __init__(self, cell: dict, parent=None):
        super().__init__(parent)
        self.setObjectName("CellPanel")
        self.setStyleSheet("QLabel { background: transparent; }")
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(6, 2, 6, 2)
        outer.setSpacing(6)
        self._statistics = QWidget(self)
        self._statistics.setObjectName("CellStatistics")
        left = QVBoxLayout(self._statistics)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(2)
        self._title = QLabel(self._statistics)
        self._title.setTextFormat(Qt.RichText)
        self._broad = QLabel(self._statistics)
        self._broad.setObjectName("BroadCellType")
        self._fine = QLabel(self._statistics)
        self._fine.setObjectName("FineCellType")
        self._summary = QLabel(self._statistics)
        for label in (self._broad, self._fine):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
        self._summary.setTextFormat(Qt.RichText)
        self._summary.setWordWrap(True)
        self._summary.setStyleSheet("color: #e6ebf2; font-size: 10pt;")
        self._summary.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        for label in (self._title, self._broad, self._fine, self._summary):
            left.addWidget(label)
        left.addStretch(1)
        outer.addWidget(self._statistics)
        self._pie = CellInfoPieChart(self)
        self._pie.setFixedSize(170, 170)
        outer.addWidget(self._pie, 0, Qt.AlignTop)
        # Only capped (WTA) cells show the ranked legend beside the pie.
        self._pie_legend = CellInfoPieLegend(self)
        self._pie_legend.setVisible(False)
        outer.addWidget(self._pie_legend, 0, Qt.AlignTop)
        self._gene_scroll = QScrollArea(self)
        self._gene_scroll.setObjectName("CellGenes")
        self._gene_scroll.setWidgetResizable(True)
        self._gene_scroll.setFrameShape(QScrollArea.NoFrame)
        self._gene_scroll.setStyleSheet("background: transparent;")
        self._gene_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._gene_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._gene_scroll.setFixedHeight(150)
        self._gene_list = QLabel(self._gene_scroll)
        self._gene_list.setTextFormat(Qt.RichText)
        self._gene_list.setWordWrap(False)
        self._gene_list.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._gene_scroll.setWidget(self._gene_list)
        outer.addWidget(self._gene_scroll, 0, Qt.AlignTop)
        self.set_cell(cell)

    def set_cell(self, cell: dict):
        color = str(cell.get("color", "#ffffff"))
        self._title.setText(f"Cell {html.escape(str(cell.get('display_cell_id', cell.get('cell_id', ''))))}")
        self._title.setStyleSheet(f"color: {color}; font-size: 13pt; font-weight: bold;")
        pciseq = cell.get("annotation_method") == "pciseq"
        self._broad.setText(f"{'pciSeq' if pciseq else 'Broad'}: {cell.get('broad_cell_type', 'Unannotated')}")
        self._fine.setText(f"{'Type' if cell.get('selected_cell_type') else 'Fine'}: "
                           f"{cell.get('selected_cell_type') or cell.get('fine_cell_type', 'Unannotated')}")
        self._broad.setStyleSheet(f"color: {_rgba_css_color(cell.get('broad_cell_type_rgba'))}; font-size: 13pt; font-weight: bold;")
        self._fine.setStyleSheet(f"color: {_rgba_css_color(cell.get('selected_cell_type_rgba', cell.get('fine_cell_type_rgba')))}; font-size: 13pt; font-weight: bold;")
        self._fine.setVisible(not pciseq)
        self._summary.setText(_cell_summary_html(cell))
        self._summary.ensurePolished()
        document = QTextDocument()
        document.setDefaultFont(self._summary.font())
        document.setHtml(self._summary.text())
        width = max(document.idealWidth(), self._title.sizeHint().width(),
                    min(280, self._broad.sizeHint().width()),
                    min(280, self._fine.sizeHint().width()) if not pciseq else 0)
        self._statistics.setFixedWidth(int(min(310, max(170, width + 8))))
        gene_rows = list(cell.get("gene_rows", []))
        if _cell_wta_capped(cell):
            self._pie.set_slices(_cell_pie_slices(gene_rows, CELL_PIE_MAX_SLICES),
                                 min_glyph_deg=CELL_PIE_MIN_GLYPH_DEG)
            legend = _cell_pie_legend_rows(gene_rows)
            self._pie_legend.set_rows(legend)
            self._pie_legend.setVisible(bool(legend))
        else:
            self._pie.set_slices(_cell_pie_slices(gene_rows, None))
            self._pie_legend.set_rows([])
            self._pie_legend.setVisible(False)
        self._gene_list.setText(_cell_gene_list_html(cell))
        self._gene_list.ensurePolished()
        document.setDefaultFont(self._gene_list.font())
        # Measure the rows initially in view. A long rare gene farther down
        # remains scrollable without reserving blank width beside the top genes.
        visible_rows = {**cell, "gene_rows": cell.get("gene_rows", [])[:8]}
        visible_html = _cell_gene_list_html(visible_rows, max_rows=8)
        all_rows = list(cell.get("gene_rows", []))
        if _cell_wta_capped(cell) and len(all_rows) > CELL_GENE_LIST_MAX_ROWS:
            # The capped list ends in a 'N more genes' footer; size for it too,
            # or it alone would raise a horizontal scrollbar over the rows.
            visible_html += _cell_gene_list_footer_html(all_rows[CELL_GENE_LIST_MAX_ROWS:])
        document.setHtml(visible_html)
        natural = int(document.idealWidth()) + self._gene_scroll.verticalScrollBar().sizeHint().width() + 8
        # A rare long gene name must not widen the entire cell panel. Keep its
        # full text available via the gene list's own horizontal scrollbar.
        self._gene_scroll.setFixedWidth(min(190, natural))
        self.updateGeometry()


class CellInfoOverlay(QWidget):
    """Docked bottom bar summarising every currently highlighted cell.

    A persistent instruction header sits above a row of selected-cell panels.
    Prefer enough height for every measurement, but allow scrolling on small
    windows instead of forcing the canvas and status bar off screen.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CellInfoOverlay")
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet(
            "#CellInfoOverlay { background: #14161c; }"
            " QLabel { color: #f0f0f0; background: transparent; }"
        )
        self._preferred_height = 320
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        outer = QVBoxLayout()
        outer.setContentsMargins(8, 6, 8, 4)
        outer.setSpacing(4)

        self._instruction = QLabel(
            "To deselect all currently highlighted cells, close this window "
            "with the X in the top left of the window", self
        )
        self._instruction.setStyleSheet("color: #9aa4b2; font-size: 9pt;")
        self._instruction.setWordWrap(True)
        outer.addWidget(self._instruction)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.NoFrame)
        self._scroll.setStyleSheet("background: transparent;")
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self._row = QWidget(self._scroll)
        self._row_layout = QHBoxLayout()
        self._row_layout.setContentsMargins(0, 0, 0, 0)
        self._row_layout.setSpacing(0)
        self._row_layout.addStretch(1)  # trailing stretch packs panels to the left
        self._row.setLayout(self._row_layout)
        self._scroll.setWidget(self._row)
        outer.addWidget(self._scroll, 1)

        self.setLayout(outer)

    def minimumSizeHint(self):
        # A dock's preferred content height must never become the main window's
        # minimum height. The canvas and status bar must still fit small screens.
        return QSize(120, 100)

    def sizeHint(self):
        return QSize(800, self._preferred_height)

    def _divider(self) -> QFrame:
        line = QFrame(self._row)
        line.setObjectName("CellDivider")
        line.setFixedWidth(3)
        line.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        line.setStyleSheet("#CellDivider { background: rgba(255, 255, 255, 90); }")
        return line

    def set_cells(self, cells: list[dict]):
        """Reuse panels and their child widgets across loading/click updates."""
        previous = getattr(self, "_panels_by_key", {})
        panels = {}
        old_dividers = []
        while self._row_layout.count():
            item = self._row_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and not isinstance(widget, _CellPanel):
                old_dividers.append(widget)
        for index, cell in enumerate(cells):
            key = (str(cell.get("display_cell_id", cell.get("cell_id", ""))), str(cell.get("color", "")))
            panel = previous.pop(key, None)
            if panel is None:
                panel = _CellPanel(cell, self._row)
            else:
                panel.set_cell(cell)
            if index:
                divider = old_dividers.pop() if old_dividers else self._divider()
                self._row_layout.addWidget(divider)
            self._row_layout.addWidget(panel)
            panels[key] = panel
        for widget in [*previous.values(), *old_dividers]:
            widget.hide()
            widget.deleteLater()
        self._panels_by_key = panels
        self._row_layout.addStretch(1)
        # The preferred height must include wrapped type names and summaries.
        # minimumSizeHint omits that space and can clip the last statistics row.
        self._preferred_height = max(260, self._row.sizeHint().height() + 65)
        self.updateGeometry()

    def cell_panels(self) -> list[_CellPanel]:
        panels = []
        for i in range(self._row_layout.count()):
            widget = self._row_layout.itemAt(i).widget()
            if isinstance(widget, _CellPanel):
                panels.append(widget)
        return panels


class _WidgetResizeRelay(QObject):
    """Forwards a parent widget's resize events to a callback (event filter)."""

    def __init__(self, callback):
        super().__init__()
        self._callback = callback

    def eventFilter(self, _obj, event):  # noqa: N802 (Qt override)
        if event.type() in (QEvent.Resize, QEvent.Show):
            try:
                self._callback()
            except Exception:
                pass
        return False


class RegistrationCloseGuard(QObject):
    """Ask before closing the window while a registration session has unsaved changes."""

    def __init__(self, controller, parent: QObject):
        super().__init__(parent)
        self._controller = controller

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        if event.type() == QEvent.Close:
            confirm = getattr(self._controller, "confirm_close_registration", None)
            if confirm is not None and not confirm():
                event.ignore()
                return True
        return False


class ScaleBarOverlay(QWidget):
    """Bottom-right canvas overlay: a fixed-length bar labelled with the micron
    distance it currently spans.

    The bar is a fixed fraction of the canvas width and never changes size; only
    the label changes as the camera zooms. The label is large, bold, white with a
    black outline so it reads over any background.
    """

    def __init__(self, parent=None, width_fraction: float = 0.25, margin: int = 28):
        super().__init__(parent)
        self._um_per_px: float | None = None
        self._width_fraction = float(width_fraction)
        self._margin = int(margin)
        self._bar_px = 100
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.reposition()

    def set_um_per_px(self, um_per_px: float | None):
        self._um_per_px = float(um_per_px) if um_per_px and um_per_px > 0 else None
        self.update()

    def reposition(self):
        """Size the bar to a quarter of the canvas width and pin bottom-right."""
        parent = self.parentWidget()
        if parent is None:
            return
        visible = parent.visibleRegion().boundingRect()
        if visible.isEmpty():
            visible = parent.rect()
        pw, ph = visible.width(), visible.height()
        self._bar_px = max(20, int(pw * self._width_fraction))
        pad = 6
        w = self._bar_px + 2 * pad
        h = 66
        self.setGeometry(visible.left() + max(0, pw - self._margin - w),
                         visible.top() + max(0, ph - self._margin - h), w, h)
        self.update()

    @staticmethod
    def _format_um(um: float) -> str:
        if um >= 100:
            return f"{um:.0f} µm"
        if um >= 10:
            return f"{um:.1f} µm"
        return f"{um:.2f} µm"

    def paintEvent(self, _event):  # noqa: N802 (Qt override)
        if self._um_per_px is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        pad = 6
        x0, x1 = pad, pad + self._bar_px
        bar_y = self.height() - 12
        tick = 7
        # Draw the bar + end ticks twice: a thick black outline then a white line.
        for color, width in ((QColor(0, 0, 0), 7), (QColor(255, 255, 255), 3)):
            pen = QPen(color)
            pen.setWidth(width)
            pen.setCapStyle(Qt.FlatCap)
            painter.setPen(pen)
            painter.drawLine(x0, bar_y, x1, bar_y)
            painter.drawLine(x0, bar_y - tick, x0, bar_y + tick)
            painter.drawLine(x1, bar_y - tick, x1, bar_y + tick)

        text = self._format_um(self._bar_px * self._um_per_px)
        font = QFont()
        font.setBold(True)
        font.setPointSize(22)
        metrics = QFontMetricsF(font)
        tx = x0 + (self._bar_px - metrics.horizontalAdvance(text)) / 2.0
        ty = bar_y - tick - 8.0  # text baseline sits just above the bar
        path = QPainterPath()
        path.addText(tx, ty, font, text)
        # Draw the outline first (black stroke, no fill), then the white glyph
        # fill on top. A stroked pen is centred on the glyph edge, so filling
        # white afterwards covers the inner half and leaves only a thin outer
        # black outline -- keeping the white interior fully visible.
        outline = QPen(QColor(0, 0, 0))
        outline.setWidthF(5.0)
        outline.setJoinStyle(Qt.RoundJoin)
        painter.setPen(outline)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(255, 255, 255)))
        painter.drawPath(path)
        painter.end()


def _gene_aggregate_thumbnail(px: int = 30) -> QPixmap:
    """Return a compact multicolour transcript thumbnail for the aggregate row."""
    pixmap = QPixmap(px, px)
    pixmap.fill(QColor(8, 10, 14))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    colors = (
        QColor("#22d3ee"),
        QColor("#a3e635"),
        QColor("#f472b6"),
        QColor("#facc15"),
        QColor("#8b5cf6"),
    )
    points = ((6, 7), (15, 5), (23, 9), (9, 15), (19, 16), (6, 24), (15, 25), (24, 23))
    painter.setPen(Qt.NoPen)
    for index, (x, y) in enumerate(points):
        painter.setBrush(QBrush(colors[index % len(colors)]))
        painter.drawEllipse(QPointF(float(x), float(y)), 2.0, 2.0)
    painter.end()
    return pixmap


class GeneLayerAggregateRow(QFrame):
    """One layer-list row controlling all hidden transcript marker layers."""

    def __init__(self, viewer, parent=None, *, platform: str | None = None):
        super().__init__(parent)
        self.viewer = viewer
        self.platform = None if platform is None else str(platform).upper()
        self._display_enabled = True
        self.setObjectName("GeneLayerAggregateRow")
        self.setFixedHeight(38)
        row_label = "Genes" if self.platform is None else f"{self.platform} Genes"
        self.setToolTip(f"Controls the visibility of {row_label} layers")
        self.setStyleSheet(
            "#GeneLayerAggregateRow {"
            " background: rgba(104, 116, 132, 105);"
            " border: 1px solid rgba(180, 190, 205, 65); border-radius: 3px; }"
            "#GeneLayerAggregateRow QLabel { background: transparent; }"
        )

        thumbnail = QLabel()
        thumbnail.setPixmap(_gene_aggregate_thumbnail())
        thumbnail.setFixedSize(32, 32)

        self.visibility_button = QToolButton()
        self.visibility_button.setAutoRaise(True)
        self.visibility_button.setFixedSize(32, 32)
        self.visibility_button.setIconSize(QSize(20, 20))
        self.visibility_button.clicked.connect(self.toggle_visibility)

        label = QLabel(row_label)
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        label.setAlignment(Qt.AlignVCenter | Qt.AlignHCenter)
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        layer_type = QLabel("•••")
        layer_type.setAlignment(Qt.AlignCenter)
        layer_type.setToolTip("Points layers")

        layout = QHBoxLayout()
        layout.setContentsMargins(3, 2, 8, 2)
        layout.setSpacing(5)
        layout.addWidget(thumbnail)
        layout.addWidget(self.visibility_button)
        layout.addWidget(label, 1)
        layout.addWidget(layer_type)
        self.setLayout(layout)
        self.setVisible(False)

    def gene_layers(self) -> list:
        layers = []
        for layer in self.viewer.layers:
            identity = layer_identity_from_layer(layer)
            if self.platform is None:
                if identity is None and str(getattr(layer, "name", "")).startswith(
                    "Genes | "
                ):
                    layers.append(layer)
                continue
            paired_metadata = dict(getattr(layer, "metadata", {}) or {}).get(
                "napari_compare_paired_layer", {}
            )
            is_placeholder = bool(
                paired_metadata.get("placeholder", False)
                if hasattr(paired_metadata, "get")
                else False
            )
            if (
                identity is not None
                and identity.platform == self.platform
                and identity.role in {"genes", "transcripts"}
                and not is_placeholder
            ):
                layers.append(layer)
        return layers

    def set_display_enabled(self, enabled: bool) -> None:
        """Show this aggregate only in its corresponding viewer mode."""
        self._display_enabled = bool(enabled)
        self.refresh()

    def refresh(self):
        layers = self.gene_layers()
        self.setVisible(self._display_enabled and bool(layers))
        if not layers:
            return
        all_visible = all(bool(getattr(layer, "visible", False)) for layer in layers)
        icon_name = "visibility" if all_visible else "visibility_off"
        try:
            from napari.resources import get_icon_path

            self.visibility_button.setIcon(QIcon(get_icon_path(icon_name)))
        except Exception:
            self.visibility_button.setText("●" if all_visible else "○")
        action = "Hide" if all_visible else "Show"
        scope = "gene" if self.platform is None else f"{self.platform} gene"
        self.visibility_button.setToolTip(f"{action} all {scope} layers")
        row_label = "Genes" if self.platform is None else f"{self.platform} Genes"
        self.setToolTip(
            f"{row_label} — {len(layers)} underlying transcript marker layer(s); "
            f"click the eye to {action.lower()} all"
        )

    def toggle_visibility(self):
        layers = self.gene_layers()
        if not layers:
            return
        visible = not all(bool(getattr(layer, "visible", False)) for layer in layers)
        for layer in layers:
            layer.visible = visible
        self.refresh()


class _ContentHeightLayerListItem(QWidgetItem):
    """Prefer the rendered rows' height instead of QListView's generic hint."""

    def sizeHint(self):
        hint = super().sizeHint()
        return QSize(hint.width(), self.widget().maximumHeight())


class NapariLeftPanelAdapter(QObject):
    """Apply the viewer-specific, non-destructive presentation of napari's left dock."""

    def __init__(self, viewer, settings=None):
        qt_viewer = viewer.window._qt_viewer
        super().__init__(qt_viewer)
        self.viewer = viewer
        self.qt_viewer = qt_viewer
        self._refresh_pending = False
        # Weak references are essential here: each Points layer can own millions
        # of coordinates and must be collectable when a dataset is replaced.
        self._observed_gene_layers = WeakSet()
        self._layer_base_affines = WeakKeyDictionary()
        self._layer_base_bounds = WeakKeyDictionary()
        self._rotation_angle = 0.0
        self._rotation_settings = settings if settings is not None else QSettings(
            "Napari Compare Xenium MERSCOPE", "Spatialomics Viewer"
        )
        self._rotation_settings_key = None
        self._layer_controls_expanded = True
        self._expanded_layer_controls_height = 260
        self._collapse_button = None
        self._paired_mode = False
        self._registration_mode = False

        # Remove layer creation shortcuts. Deletion remains available for
        # standalone sessions and is guarded while a paired grid is active.
        layer_buttons = qt_viewer.layerButtons
        for name in ("newPointsButton", "newShapesButton", "newLabelsButton"):
            button = getattr(layer_buttons, name, None)
            if button is not None:
                button.hide()

        # Keep only napari's reset-to-original-view action in the lower toolbar.
        viewer_buttons = qt_viewer.viewerButtons
        for name in (
            "consoleButton",
            "ndisplayButton",
            "rollDimsButton",
            "transposeDimsButton",
            "gridViewButton",
        ):
            button = getattr(viewer_buttons, name, None)
            if button is not None:
                button.hide()

        home_button = getattr(viewer_buttons, "resetViewButton", None)
        delete_button = getattr(layer_buttons, "deleteButton", None)
        if home_button is not None and delete_button is not None:
            viewer_buttons.layout().removeWidget(home_button)
            home_button.setParent(layer_buttons)
            home_button.setFixedSize(delete_button.sizeHint())
            home_button.setIconSize(delete_button.iconSize())
            layer_buttons.layout().insertWidget(
                layer_buttons.layout().indexOf(delete_button), home_button)
            home_button.show()
            viewer_buttons.hide()

        self._layer_view = qt_viewer.layers
        self._delete_button = getattr(layer_buttons, "deleteButton", None)
        self._delete_button_was_enabled = (
            bool(self._delete_button.isEnabled())
            if self._delete_button is not None
            else False
        )
        self._delete_button_tooltip = (
            str(self._delete_button.toolTip())
            if self._delete_button is not None
            else ""
        )
        self._default_drag_drop_mode = self._layer_view.dragDropMode()
        self._default_edit_triggers = self._layer_view.editTriggers()
        layer_list_container = qt_viewer.dockLayerList.inner_widget()
        self._gene_rows_container = QWidget(layer_list_container)
        gene_rows_layout = QVBoxLayout(self._gene_rows_container)
        gene_rows_layout.setContentsMargins(0, 0, 0, 0)
        gene_rows_layout.setSpacing(2)
        self.gene_row = GeneLayerAggregateRow(
            viewer, self._gene_rows_container
        )
        gene_rows_layout.addWidget(self.gene_row)
        self.paired_gene_rows = {
            platform: GeneLayerAggregateRow(
                viewer, self._gene_rows_container, platform=platform
            )
            for platform in ("MERSCOPE", "XENIUM")
        }
        for row in self.paired_gene_rows.values():
            gene_rows_layout.addWidget(row)
        layer_list_layout = layer_list_container.layout()
        # Native order is layer buttons, layer list, viewer buttons. The custom
        # row belongs immediately below the list, where the underlying gene block
        # previously appeared.
        layer_list_layout.insertWidget(2, self._gene_rows_container)
        self.rotation_control = self._build_rotation_control(layer_list_container)
        layer_list_layout.insertWidget(3, self.rotation_control)
        # Fit the list to visible rows, then leave spare room below Genes and
        # the toolbar. Long lists scroll within the remaining dock height.
        self._layer_view.setMinimumHeight(0)
        self._layer_view.setMaximumHeight(16777215)
        self._layer_view.setSizePolicy(
            self._layer_view.sizePolicy().horizontalPolicy(),
            QSizePolicy.Expanding,
        )
        list_index = layer_list_layout.indexOf(self._layer_view)
        layer_list_layout.takeAt(list_index)
        layer_list_layout.insertItem(list_index, _ContentHeightLayerListItem(self._layer_view))
        layer_list_layout.addStretch(1)
        self._layer_list_container = layer_list_container
        self._list_resize_relay = _WidgetResizeRelay(self._fit_layer_list_height)
        layer_list_container.installEventFilter(self._list_resize_relay)

        for event_name in ("inserted", "removed", "moved", "reordered", "renamed"):
            emitter = getattr(viewer.layers.events, event_name, None)
            if emitter is not None:
                emitter.connect(self._on_layers_changed)

        self._controls_dock = qt_viewer.dockLayerControls
        self._layer_controls = self._controls_dock.inner_widget()
        self._controls_dock.visibilityChanged.connect(self._on_controls_dock_visibility)
        self._install_collapse_button()

        self._refresh_gene_presentation()
        self.set_layer_controls_expanded(False)

    def _on_layers_changed(self, _event=None):
        self._register_layers_for_rotation()
        self._apply_rotation_to_layers()
        self._schedule_gene_refresh()

    def _apply_layer_list_guards(self) -> None:
        """Guard the layer list while a paired grid or a registration session is active."""
        guarded = self._paired_mode or self._registration_mode
        if self._delete_button is not None:
            self._delete_button.setEnabled(
                False if guarded else self._delete_button_was_enabled
            )
            if self._registration_mode:
                tooltip = (
                    "Registration layers belong to the session; "
                    "open another dataset to unload them."
                )
            elif self._paired_mode:
                tooltip = "Unload paired layers from the Viewer Controls panel."
            else:
                tooltip = self._delete_button_tooltip
            self._delete_button.setToolTip(tooltip)
        self._layer_view.setDragDropMode(
            QAbstractItemView.NoDragDrop if guarded else self._default_drag_drop_mode
        )
        self._layer_view.setEditTriggers(
            QAbstractItemView.NoEditTriggers if guarded else self._default_edit_triggers
        )

    def set_paired_mode(self, enabled: bool) -> None:
        """Guard paired grid membership while preserving visibility toggles."""
        self._paired_mode = bool(enabled)
        self._apply_layer_list_guards()
        self._refresh_gene_presentation()

    def set_registration_mode(self, active: bool) -> None:
        """Force display rotation to 0 and guard the layer list during a registration session."""
        self._registration_mode = bool(active)
        if self._registration_mode:
            self.set_rotation_angle(0.0)
            self._rotation_settings_key = None
            self.rotation_save_button.setEnabled(False)
            self.rotation_control.setToolTip(
                "Display rotation is off during manual registration; "
                "use the Coarse alignment controls."
            )
        else:
            self.rotation_control.setToolTip(
                "Rotate all dataset layers together around their shared centre"
            )
        self._apply_layer_list_guards()
        self._update_rotation_control_enabled()

    def _build_rotation_control(self, parent) -> QWidget:
        control = QWidget(parent)
        control.setObjectName("DatasetRotationControl")
        control.setToolTip("Rotate all dataset layers together around their shared centre")

        label = QLabel("Rotation", control)
        self.rotation_slider = QSlider(Qt.Horizontal, control)
        self.rotation_slider.setObjectName("DatasetRotationSlider")
        # Hundredths of a degree keep the slider and precise input lossless.
        self.rotation_slider.setRange(0, 36000)
        self.rotation_slider.setSingleStep(100)
        self.rotation_slider.setPageStep(1000)
        self.rotation_slider.setToolTip("Dataset rotation from 0° to 360°")

        self.rotation_spin = QDoubleSpinBox(control)
        self.rotation_spin.setObjectName("DatasetRotationAngle")
        self.rotation_spin.setRange(0.0, 360.0)
        self.rotation_spin.setDecimals(2)
        self.rotation_spin.setSingleStep(0.1)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.setKeyboardTracking(False)
        self.rotation_spin.setToolTip("Enter an exact dataset rotation angle")

        layout = QHBoxLayout(control)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(6)
        layout.addWidget(label)
        layout.addWidget(self.rotation_slider, 1)
        layout.addWidget(self.rotation_spin)
        self.rotation_save_button = QPushButton("Save", control)
        self.rotation_save_button.setToolTip("Save this rotation for the next time this dataset is opened")
        self.rotation_save_button.setEnabled(False)
        self.rotation_save_button.clicked.connect(self.save_rotation)
        layout.addWidget(self.rotation_save_button)

        self.rotation_slider.valueChanged.connect(self._on_rotation_slider_changed)
        self.rotation_spin.valueChanged.connect(self._on_rotation_spin_changed)
        self._register_layers_for_rotation()
        control.setEnabled(any(layer in self._layer_base_affines for layer in self.viewer.layers))
        return control

    def set_rotation_dataset(self, paths):
        """Restore the saved angle for a standalone store or an aligned pair."""
        canonical = [str(Path(path).expanduser().resolve()) for path in paths]
        identity = json.dumps(canonical, separators=(",", ":"))
        self._rotation_settings_key = "dataset_rotations/" + hashlib.sha256(identity.encode()).hexdigest()
        try:
            angle = float(self._rotation_settings.value(self._rotation_settings_key, 0.0))
            if not np.isfinite(angle) or not 0.0 <= angle <= 360.0:
                angle = 0.0
        except (TypeError, ValueError):
            angle = 0.0
        self.set_rotation_angle(angle)
        self.rotation_save_button.setEnabled(True)

    def save_rotation(self):
        """Persist only the display angle, leaving the source store untouched."""
        if self._rotation_settings_key is None:
            return
        self._rotation_settings.setValue(self._rotation_settings_key, self._rotation_angle)
        self._rotation_settings.sync()
        if self._rotation_settings.status() != QSettings.NoError:
            self.viewer.status = "Could not save rotation: viewer settings are not writable."
            return
        self.viewer.status = f"Saved rotation: {self._rotation_angle:.2f}°"

    def unrotate_world_xy(self, xy):
        """Convert displayed world coordinates back to the source micron frame."""
        origin = self._rotation_origin()
        if origin is None:
            return xy
        inverse = self._world_rotation_matrix(2, -self._rotation_angle, origin)
        yx = inverse @ np.asarray([xy[1], xy[0], 1.0])
        return float(yx[1]), float(yx[0])

    def _on_rotation_slider_changed(self, value: int):
        angle = float(value) / 100.0
        self.rotation_spin.blockSignals(True)
        self.rotation_spin.setValue(angle)
        self.rotation_spin.blockSignals(False)
        self.set_rotation_angle(angle)

    def _on_rotation_spin_changed(self, value: float):
        angle = float(value)
        self.rotation_slider.blockSignals(True)
        self.rotation_slider.setValue(int(round(angle * 100.0)))
        self.rotation_slider.blockSignals(False)
        self.set_rotation_angle(angle)

    def set_rotation_angle(self, angle: float):
        """Rotate every layer by ``angle`` degrees in their shared world space."""
        self._rotation_angle = min(360.0, max(0.0, float(angle)))
        for widget, value in (
            (self.rotation_spin, self._rotation_angle),
            (self.rotation_slider, int(round(self._rotation_angle * 100))),
        ):
            blocked = widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(blocked)
        self._register_layers_for_rotation()
        self._apply_rotation_to_layers()

    def _register_layers_for_rotation(self):
        for layer in self.viewer.layers:
            if is_registration_layer(layer):
                self._layer_base_affines.pop(layer, None)
                self._layer_base_bounds.pop(layer, None)
                continue
            if layer in self._layer_base_affines or int(getattr(layer, "ndim", 0)) < 2:
                continue
            affine = getattr(layer, "affine", None)
            matrix = getattr(affine, "affine_matrix", None)
            if matrix is None:
                continue
            self._layer_base_affines[layer] = np.asarray(matrix, dtype=float).copy()
            try:
                extent = np.asarray(layer.extent.world, dtype=float)
                bounds = extent[:, -2:]
            except Exception:
                continue
            if bounds.shape == (2, 2) and np.all(np.isfinite(bounds)):
                self._layer_base_bounds[layer] = bounds.copy()

    def _rotation_origin(self) -> np.ndarray | None:
        bounds = [
            self._layer_base_bounds[layer]
            for layer in self.viewer.layers
            if layer in self._layer_base_bounds
            and not is_registration_layer(layer)
            and getattr(layer, "name", "") not in (ROI_OUTLINE_LAYER, ROI_CELLS_LAYER)
            and not (
                (identity := layer_identity_from_layer(layer)) is not None
                and identity.element_key == ROI_PAIRED_ELEMENT
            )
        ]
        if not bounds:
            return None
        minima = np.min(np.stack([bound[0] for bound in bounds]), axis=0)
        maxima = np.max(np.stack([bound[1] for bound in bounds]), axis=0)
        return (minima + maxima) / 2.0

    @staticmethod
    def _world_rotation_matrix(ndim: int, angle: float, origin: np.ndarray) -> np.ndarray:
        matrix = np.eye(ndim + 1, dtype=float)
        radians = np.deg2rad(angle)
        cosine = float(np.cos(radians))
        sine = float(np.sin(radians))
        first, second = ndim - 2, ndim - 1
        matrix[first, first] = cosine
        matrix[first, second] = -sine
        matrix[second, first] = sine
        matrix[second, second] = cosine

        pivot = np.asarray(origin, dtype=float)
        rotation = matrix[np.ix_([first, second], [first, second])]
        matrix[[first, second], -1] = pivot - rotation @ pivot
        return matrix

    def _apply_rotation_to_layers(self):
        origin = self._rotation_origin()
        if origin is None:
            self._update_rotation_control_enabled()
            return
        for layer in self.viewer.layers:
            base = self._layer_base_affines.get(layer)
            if base is None or is_registration_layer(layer):
                continue
            ndim = int(base.shape[0] - 1)
            rotation = self._world_rotation_matrix(ndim, self._rotation_angle, origin)
            target = rotation @ base
            current = getattr(getattr(layer, "affine", None), "affine_matrix", None)
            if current is not None and np.allclose(
                np.asarray(current, dtype=float), target, rtol=0.0, atol=1e-12
            ):
                continue
            layer.affine = target
        self._update_rotation_control_enabled()

    def _update_rotation_control_enabled(self):
        enabled = (not self._registration_mode) and any(
            layer in self._layer_base_affines for layer in self.viewer.layers
        )
        if hasattr(self, "rotation_control"):
            self.rotation_control.setEnabled(enabled)

    def _observe_gene_layer(self, layer):
        if layer in self._observed_gene_layers:
            return
        self._observed_gene_layers.add(layer)
        for event_name in ("visible", "name"):
            emitter = getattr(getattr(layer, "events", None), event_name, None)
            if emitter is not None:
                emitter.connect(self._on_layers_changed)

    def _schedule_gene_refresh(self):
        if self._refresh_pending:
            return
        self._refresh_pending = True
        QTimer.singleShot(0, self._refresh_gene_presentation)

    def _refresh_gene_presentation(self):
        self._refresh_pending = False
        self._register_layers_for_rotation()
        self._update_rotation_control_enabled()
        hidden_gene_names: set[str] = set()
        for layer in self.viewer.layers:
            identity = layer_identity_from_layer(layer)
            is_gene_layer = (
                identity is not None
                and identity.role in {"genes", "transcripts"}
            ) or (
                identity is None
                and str(getattr(layer, "name", "")).startswith("Genes | ")
            )
            if is_gene_layer:
                self._observe_gene_layer(layer)
                hidden_gene_names.add(str(getattr(layer, "name", "")))

        # The visible Qt model is reverse-proxied, so filter by displayed name
        # rather than assuming a relationship between list/model row numbers.
        model = self._layer_view.model()
        for row in range(model.rowCount()):
            index = model.index(row, 0)
            name = str(index.data(Qt.DisplayRole) or "")
            hidden = name in hidden_gene_names
            self._layer_view.setRowHidden(row, hidden)
        self.gene_row.set_display_enabled(not self._paired_mode)
        for row in self.paired_gene_rows.values():
            row.set_display_enabled(self._paired_mode)
        self._gene_rows_container.setVisible(
            any(
                not row.isHidden()
                for row in (self.gene_row, *self.paired_gene_rows.values())
            )
        )
        self._fit_layer_list_height()

    def _fit_layer_list_height(self):
        """Keep Genes directly after the visible rows; scroll long layer lists."""
        view = self._layer_view
        model = view.model()
        rows_height = sum(max(1, view.sizeHintForRow(row))
                          for row in range(model.rowCount()) if not view.isRowHidden(row))
        desired = rows_height + 2 * view.frameWidth()
        if view.horizontalScrollBar().isVisible():
            desired += view.horizontalScrollBar().sizeHint().height()
        container = self._layer_list_container
        layout = container.layout()
        reserved = layout.contentsMargins().top() + layout.contentsMargins().bottom()
        visible_count = 0
        for index in range(layout.count()):
            widget = layout.itemAt(index).widget()
            if widget is not None and widget is not view and not widget.isHidden():
                reserved += widget.sizeHint().height()
                visible_count += 1
        reserved += max(0, layout.spacing()) * visible_count
        available = max(0, container.height() - reserved)
        height = min(desired, available)
        if view.maximumHeight() != height:
            view.setMaximumHeight(height)

    def _on_controls_dock_visibility(self, visible: bool):
        if visible:
            QTimer.singleShot(0, self._install_collapse_button)

    def _install_collapse_button(self):
        title = getattr(self._controls_dock, "title", None)
        if title is None or title.layout() is None:
            return
        existing = getattr(title, "_napari_compare_collapse_button", None)
        if existing is not None:
            self._collapse_button = existing
            self._update_collapse_button()
            return
        button = QPushButton(title)
        button.setObjectName("LayerControlsCollapseButton")
        button.setStyleSheet(
            "QPushButton { min-width: 18px; max-width: 18px;"
            " min-height: 16px; max-height: 16px; padding: 0; border: none; }"
        )
        button.setFlat(True)
        button.setFixedSize(22, 18)
        button.clicked.connect(self.toggle_layer_controls)
        title.layout().insertWidget(max(0, title.layout().count() - 1), button)
        title._napari_compare_collapse_button = button
        self._collapse_button = button
        self._update_collapse_button()

    def _update_collapse_button(self):
        if self._collapse_button is None:
            return
        if self._layer_controls_expanded:
            self._collapse_button.setText("▾")
            self._collapse_button.setToolTip("Collapse layer controls")
        else:
            self._collapse_button.setText("▸")
            self._collapse_button.setToolTip("Expand layer controls")

    def toggle_layer_controls(self):
        self.set_layer_controls_expanded(not self._layer_controls_expanded)

    def expand_layer_controls(self):
        self.set_layer_controls_expanded(True)

    def set_layer_controls_expanded(self, expanded: bool):
        expanded = bool(expanded)
        dock = self._controls_dock
        if expanded == self._layer_controls_expanded and self._collapse_button is not None:
            self._update_collapse_button()
            return

        if not expanded and dock.height() > 60:
            self._expanded_layer_controls_height = max(180, int(dock.height()))
        self._layer_controls_expanded = expanded
        self._layer_controls.setVisible(expanded)
        if expanded:
            dock.setMinimumHeight(50)
            dock.setMaximumHeight(16777215)
            requested_height = self._expanded_layer_controls_height
        else:
            title = getattr(dock, "title", None)
            title_height = title.sizeHint().height() if title is not None else 20
            requested_height = max(24, int(title_height) + 4)
            dock.setMinimumHeight(requested_height)
            dock.setMaximumHeight(requested_height)
        self._update_collapse_button()

        main_window = getattr(self.viewer.window, "_qt_window", None)
        resize_docks = getattr(main_window, "resizeDocks", None)
        if resize_docks is not None:
            try:
                resize_docks([dock], [requested_height], Qt.Vertical)
            except Exception:
                pass


def simplify_napari_welcome_screen(viewer) -> bool:
    """Hide napari's logo/open-file copy while retaining its rotating tip."""
    try:
        canvas = viewer.window._qt_viewer.canvas
        visuals = canvas._overlay_to_visual.get(viewer.welcome_screen, [])
        changed = False
        for visual in visuals:
            node = visual.node
            for child_name in ("logo", "header", "shortcut_keybindings", "shortcut_descriptions"):
                child = getattr(node, child_name, None)
                if child is not None:
                    child.visible = False
                    changed = True
        return changed
    except Exception as exc:
        log.debug("Could not simplify napari's welcome visual: %s", exc)
        return False


class DatasetWelcomeOverlay(QWidget):
    """Empty-canvas instruction with an arrow aimed at the dataset loader."""

    def __init__(self, viewer, target_widget, *, start_visible: bool):
        parent = viewer.window._qt_viewer.canvas.native
        super().__init__(parent)
        self.viewer = viewer
        self.target_widget = target_widget
        self._dismissed = not bool(start_visible)
        self._canvas_redraw_pending = False
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        parent.installEventFilter(self)
        target_widget.installEventFilter(self)
        viewer.layers.events.inserted.connect(self.dismiss)
        self._sync_geometry()
        self.setVisible(not self._dismissed)
        if not self._dismissed:
            viewer.welcome_screen.visible = True
            self.raise_()
        else:
            viewer.welcome_screen.visible = False
        QTimer.singleShot(0, self.update)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt override)
        if event.type() in (QEvent.Resize, QEvent.Move, QEvent.Show):
            if obj is self.parentWidget():
                self._sync_geometry()
            else:
                self.update()
        return False

    def _sync_geometry(self):
        parent = self.parentWidget()
        if parent is not None:
            self.setGeometry(parent.rect())
            self.update()

    def dismiss(self, _event=None):
        if not self._dismissed:
            self._dismissed = True
            self.viewer.welcome_screen.visible = False
            self.hide()
        # A recent-dataset selection dismisses this full-canvas Qt widget before
        # the background workers add their VisPy layers. Each later insertion
        # reaches this method again; even though dismissal is already complete,
        # it must still refresh the canvas geometry. On macOS, a redraw alone can
        # leave VisPy's OpenGL viewport stale until a dock resize occurs.
        self._schedule_canvas_redraw()

    def _schedule_canvas_redraw(self):
        if self._canvas_redraw_pending:
            return
        self._canvas_redraw_pending = True
        QTimer.singleShot(0, self._redraw_canvas)

    def _redraw_canvas(self):
        self._canvas_redraw_pending = False
        try:
            canvas = self.viewer.window._qt_viewer.canvas
        except Exception:
            return
        native = getattr(canvas, "native", None)
        scene_canvas = getattr(canvas, "_scene_canvas", None)
        try:
            # Re-run the same VisPy/Qt geometry hook that QOpenGLWidget invokes
            # after a real dock resize. The layer, extent and camera can all be
            # correct while the existing GL viewport still renders an empty
            # frame; resizeGL refreshes that viewport without visibly changing
            # either dock width.
            backend = scene_canvas._backend
            backend.resizeGL(native.width(), native.height())
        except Exception:
            pass
        try:
            scene_canvas.update()
        except Exception:
            pass
        try:
            # update() schedules the QOpenGLWidget paint; repaint() forces it in
            # this event-loop turn, after layer insertion and camera fitting.
            native.update()
            native.repaint()
        except Exception:
            pass

    def _arrow_target(self) -> QPointF:
        target_center = self.target_widget.rect().center()
        global_center = self.target_widget.mapToGlobal(target_center)
        local_center = self.mapFromGlobal(global_center)
        return QPointF(
            float(max(12, self.width() - 14)),
            float(max(55, min(self.height() - 55, local_center.y()))),
        )

    def paintEvent(self, _event):  # noqa: N802 (Qt override)
        if self._dismissed or self.width() < 240 or self.height() < 180:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        dark_theme = str(getattr(self.viewer, "theme", "dark")).lower() != "light"
        text_color = QColor("#d9dee7") if dark_theme else QColor("#27303d")
        accent = QColor("#4aa3ff") if dark_theme else QColor("#1769aa")

        width = min(760.0, max(210.0, self.width() * 0.62))
        left = max(20.0, (self.width() - width) / 2.0)
        top = max(42.0, self.height() * 0.16)
        title_rect = QRectF(left, top, width, 68.0)
        detail_rect = QRectF(left, top + 76.0, width, 156.0)

        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(28)
        painter.setFont(title_font)
        painter.setPen(QPen(text_color))
        painter.drawText(
            title_rect,
            Qt.AlignCenter | Qt.TextWordWrap,
            "Load a spatial transcriptomics dataset",
        )

        detail_font = QFont()
        detail_font.setPointSize(24)
        painter.setFont(detail_font)
        painter.drawText(
            detail_rect,
            Qt.AlignCenter | Qt.TextWordWrap,
            "Navigate to your dataset's spatialdata.zarr folder, then select "
            "that folder using the Dataset loader.",
        )

        tip = self._arrow_target()
        start = QPointF(
            min(tip.x() - 110.0, detail_rect.right() + 20.0),
            detail_rect.center().y(),
        )
        dx, dy = tip.x() - start.x(), tip.y() - start.y()
        length = float(np.hypot(dx, dy))
        if length > 1.0:
            ux, uy = dx / length, dy / length
            px, py = -uy, ux
            arrow_length, arrow_width = 36.0, 19.0
            shaft_end = QPointF(
                tip.x() - ux * arrow_length,
                tip.y() - uy * arrow_length,
            )
            pen = QPen(accent)
            pen.setWidthF(10.0)
            pen.setCapStyle(Qt.FlatCap)
            painter.setPen(pen)
            # Stop the shaft at the arrowhead base. Drawing through to the tip
            # makes the cap protrude beyond or distort the triangular head.
            painter.drawLine(start, shaft_end)
            arrow = QPolygonF(
                [
                    tip,
                    QPointF(
                        shaft_end.x() + px * arrow_width,
                        shaft_end.y() + py * arrow_width,
                    ),
                    QPointF(
                        shaft_end.x() - px * arrow_width,
                        shaft_end.y() - py * arrow_width,
                    ),
                ]
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(accent))
            painter.drawPolygon(arrow)
        painter.end()


class ComparisonViewerController(AteraTranscriptMixin):
    """Coordinate loading/clearing napari layers for each dataset."""

    def __init__(self, viewer: napari.Viewer, datasets: dict[str, DatasetConfig], args):
        self.viewer = viewer
        self.datasets = datasets
        self.args = args
        self.active_dataset: str | None = None
        self._status_callback = None
        self._progress_callback = None
        self._shape_keys_callback = None
        self._loaded_shape_keys_callback = None
        self._image_entries_callback = None
        self._loaded_image_entries_callback = None
        self._datasets_changed_callback = None
        self._paired_view_mode_callback = None
        self._dataset_capabilities_callback = None
        self._paired_dataset_loaded_callback = None
        self._cellpose_value_options_callback = None
        self._current_cortical_depth_piece_id = CORTICAL_DEPTH_DEFAULT_PIECE_ID
        self._atlas_context_features: dict[str, tuple[Path, list[dict]]] = {}
        self._active_sdata = None
        self._active_images_sdata = None
        self._paired_session: PairedDatasetSession | None = None
        self._paired_registry: PairedLayerRegistry | None = None
        self._paired_registry_repair_pending = False
        self._dataset_sessions: OrderedDict[str, DatasetSession] = OrderedDict()
        self._transcript_assignment_sources: dict[str, str] = {}
        self._dataset_load_generation = 0
        self._dataset_load_worker: object | None = None
        self._dataset_loading_key: tuple[str, bool] | None = None
        self._dataset_load_cancel = Event()
        self._task_cancel_events: dict[str, Event] = {}
        self._task_keys: dict[str, tuple] = {}
        # SpatialData/zarr metadata mutations are serialized per process.  The
        # lock is acquired only on worker threads, never while handling GUI
        # events, so it avoids duplicate cache writers without freezing Qt.
        self._cache_write_lock = RLock()
        self._store_io_slots = Semaphore(
            max(1, int(getattr(args, "background_io_workers", 2)))
        )
        self._segmentation_keys: list[str] = []
        self._image_keys: list[str] = []
        self._image_channels: list[tuple[str, str]] = []
        self._x_transform: tuple[float, float, float] | None = None
        self._y_transform: tuple[float, float, float] | None = None
        self._cellpose_value_generation = 0
        self._cellpose_value_worker: object | None = None
        # Background build bookkeeping for the heavy label / image pipelines
        # that run in napari thread_workers so the UI stays responsive.
        self._label_build_generation = 0
        self._label_build_worker: object | None = None
        self._image_build_generation = 0
        self._image_build_worker: object | None = None
        # Per-gene transcript renderer (the default + only transcript view).
        self._gene_inspector_states: dict[str, GeneInspectorState] = {}
        self._gene_build_generation = 0
        self._gene_build_worker: object | None = None
        self._gene_inspector_widget = None
        # Cell-type mask-fill overlay (one coloured Labels layer per dataset).
        self._cell_type_states: dict[str, CellTypeOverlayState] = {}
        self._cell_type_widget = None
        self._cell_type_generation = 0
        self._cell_type_worker: object | None = None
        self._cell_annotation_workers: dict[tuple[str, str], object] = {}
        # Floating UMAP view (see cell_umap.py): tab controls, window, state.
        self._umap_widget = None
        self._spatialdata_explorer = None
        self._umap_window: UmapWindow | None = None
        self._umap_state_obj: CellUmapState | None = None
        self._umap_workers: dict[tuple, object] = {}
        #: panel key -> (dataset, source, id(embedding)) currently drawn in it.
        self._umap_displayed_keys: dict[str, tuple] = {}
        self._umap_refresh_hold = 0
        self._umap_refresh_pending = False
        self._umap_point_radius = 1.0
        self._umap_lasso_armed = False
        # Hand-curated Cellpose cell groups, kept per store path so switching
        # datasets and back restores them.
        self._cell_group_widget = None
        self._hitl_crop_widget = None
        self._cell_groups_by_store: dict[str, list[CellGroup]] = {}
        self._active_cell_group_by_store: dict[str, str | None] = {}
        self._cell_group_picking = False
        self._roi_layer_generation = 0
        self._roi_cells_layer_key: tuple | None = None
        #: One-shot explanation appended to the UMAP tab's next status line.
        self._umap_status_note = ""
        # Click-to-inspect cell state: a lazily-built per-dataset transcript
        # index, the currently selected cell, and the floating summary box.
        self._cell_transcript_index: dict[str, CellTranscriptIndex] = {}
        self._cell_inspection_generation = 0
        self._cell_inspection_workers: dict[tuple[str, str], object] = {}
        self._cell_intensity_cache: dict[tuple, list[tuple[str, float | None]]] = {}
        # Per dataset, an ordered list of highlighted cells (each a dict with the
        # cell id, highlight colour, geometry-derived draw data and panel stats).
        self._selected_cells: dict[str, list[dict]] = {}
        self._paired_selected_cells: dict[str, list[tuple[object, object]]] = {
            "MERSCOPE": [],
            "XENIUM": [],
        }
        self._cell_info_overlay: CellInfoOverlay | None = None
        self._cell_info_dock = None
        self._suppress_dock_visibility = False
        # Bottom-right micron scale bar overlay + its canvas-resize relay.
        self._scale_bar: ScaleBarOverlay | None = None
        self._canvas_resize_relay: _WidgetResizeRelay | None = None
        # Qt/VisPy can retain a stale zero/old canvas viewport after progressive
        # startup loads. A real dock resize reliably repairs it; these fields
        # coordinate an imperceptible one-pixel resize/restore after each batch.
        self._viewer_controls_dock = None
        self._canvas_visibility_repair_serial = 0
        self._canvas_visibility_repair_active = False
        try:
            for event_name in ("inserted", "removed", "moved", "reordered", "renamed"):
                emitter = getattr(self.viewer.layers.events, event_name, None)
                if emitter is not None:
                    emitter.connect(self._on_paired_layer_list_changed)
        except Exception:
            log.debug("Could not install paired layer-list guards", exc_info=True)
        self._registration_dataset_loaded_callback = None
        self._registration_mode_callback = None
        self._registration_tab_callback = None
        self._registration_widget = None
        self._registration_workers: dict[str, object] = {}
        self._registration_worker_tokens: dict[str, Event] = {}
        #: Effective platform of the last standalone load (after authoritative detection).
        self.last_standalone_platform: str | None = None
        # (dataset, text): a one-shot notice (e.g. a detection re-label) that
        # prefixes that dataset's loading/loaded/failed status so the regular
        # progress messages do not overwrite it before the user can read it.
        self._pending_load_notice: tuple[str, str] | None = None
        self._registration_progress_keys: set[str] = set()
        #: staging dataset key -> store path, used while a registration store is read on a worker
        self._registration_store_paths: dict[str, Path] = {}
        self._registration = ManualRegistrationController(self)
        self._install_gene_pick_callback()
        self._install_cell_hover_status()

    # -- Manual registration plumbing (private accessors; tests build controllers with __new__) --
    def _registration_controller(self):
        return getattr(self, "_registration", None)

    def _registration_active(self) -> bool:
        registration = self._registration_controller()
        return registration is not None and bool(registration.is_active())

    def _deactivate_registration(self) -> None:
        registration = self._registration_controller()
        if registration is not None:
            registration.deactivate()

    def _confirm_leave_registration(self) -> bool:
        """Ask before replacing a registration session that has unsaved changes."""
        registration = self._registration_controller()
        if registration is None or not registration.is_active():
            return True
        return bool(registration.confirm_discard_unsaved())

    def confirm_close_registration(self) -> bool:
        """Used by the window-close guard."""
        return self._confirm_leave_registration()

    def set_status_callback(self, fn):
        self._status_callback = fn

    def set_progress_callback(self, fn):
        self._progress_callback = fn

    def set_gene_inspector_widget(self, widget):
        self._gene_inspector_widget = widget

    def set_cell_type_widget(self, widget):
        self._cell_type_widget = widget

    def set_umap_widget(self, widget):
        self._umap_widget = widget
        self._publish_umap_options()

    def set_cell_group_widget(self, widget):
        self._cell_group_widget = widget
        self._publish_cell_groups()

    def set_hitl_crop_widget(self, widget):
        """Connect the native HITL crop tab to standalone dataset activation."""
        self._hitl_crop_widget = widget
        self._publish_hitl_crops()

    def _publish_hitl_crops(self):
        widget = self._hitl_crop_widget
        if widget is not None:
            key = self._cell_group_store_key()
            config = self.datasets.get(self.active_dataset)
            widget.set_dataset(
                Path(key) if key is not None else None,
                self._config_platform(self.active_dataset, config),
            )

    def set_spatialdata_explorer(self, widget):
        self._spatialdata_explorer = widget
        self._publish_spatialdata_explorer()

    def _publish_spatialdata_explorer(self):
        widget = getattr(self, "_spatialdata_explorer", None)
        if widget is None:
            return
        stores = []
        if self._paired_session is not None:
            for name in ("MERSCOPE", "XENIUM"):
                stores.append((name, self.datasets[name].zarr_path,
                               self._paired_session.sdata[name], None))
        elif self.active_dataset is not None and self._active_sdata is not None:
            name = self.active_dataset
            stores.append((name, self.datasets[name].zarr_path,
                           self._active_sdata, self._active_images_sdata))
        widget.set_stores(stores)

    def set_viewer_controls_dock(self, dock):
        """Keep the right dock used for the startup canvas-layout repair."""
        self._viewer_controls_dock = dock

    @property
    def paired_view_mode(self) -> ViewMode | None:
        """Current simultaneous paired mode, or ``None`` in standalone mode."""
        if self._paired_session is None:
            return None
        return self._paired_session.view_mode

    def _on_paired_layer_list_changed(self, _event=None) -> None:
        """Debounce restoration after native delete, rename, or drag actions."""
        if self._paired_registry is None or self._paired_registry_repair_pending:
            return
        self._paired_registry_repair_pending = True

        def repair() -> None:
            self._paired_registry_repair_pending = False
            registry = self._paired_registry
            if registry is None:
                return
            try:
                registry.repair_order()
            except PairedViewInvariantError as exc:
                # An external plugin may have inserted an unmanaged layer. A
                # disabled grid is safer than silently routing layers into the
                # wrong platform pane; normal paired controls never hit this.
                registry.grid.enabled = False
                self._set_status(f"Paired layer layout needs attention: {exc}")
                log.warning("Could not repair paired layer layout: %s", exc)

        QTimer.singleShot(0, repair)

    def _install_gene_pick_callback(self):
        callbacks = getattr(self.viewer, "mouse_drag_callbacks", None)
        if callbacks is None:
            return
        try:
            callbacks.append(self._on_viewer_mouse_press)
        except Exception as exc:
            log.debug("Could not install transcript pick callback: %s", exc)

    def _install_cell_hover_status(self):
        """Replace napari's active-layer cursor text with cell-aware status.

        napari normally reports the selected layer name in the status bar, so
        opening the inspector often replaces useful coordinates with
        ``Cell inspector | transcript links``. Its status checker calls the
        viewer model's private calculator on a worker thread; wrapping that
        calculator keeps the hit-test off the GUI thread and works regardless
        of which layer is selected or whether the inspector dock is open.
        """
        original = getattr(self.viewer, "_calc_status_from_cursor", None)
        cursor = getattr(self.viewer, "cursor", None)
        if original is None or cursor is None:
            self._napari_status_calculator = None
            return
        self._napari_status_calculator = original

        def calculate():
            return self._cell_aware_status_from_cursor()

        try:
            object.__setattr__(self.viewer, "_calc_status_from_cursor", calculate)
        except Exception as exc:
            log.debug("Could not install cell-aware cursor status: %s", exc)
            self._napari_status_calculator = None

    def _cell_aware_status_from_cursor(self):
        """Return napari status with world coordinates and hovered-cell data."""
        original = getattr(self, "_napari_status_calculator", None)
        if self._registration_active():
            return original() if original is not None else None
        if self.active_dataset is None or self._active_sdata is None:
            return original() if original is not None else None
        if not bool(getattr(self.viewer, "mouse_over_canvas", True)):
            return original() if original is not None else None
        cursor = getattr(self.viewer, "cursor", None)
        position = getattr(cursor, "position", None)
        try:
            coords = np.asarray(position, dtype=float).ravel()
        except Exception:
            return original() if original is not None else None
        if coords.size < 2 or not np.isfinite(coords[-2:]).all():
            return original() if original is not None else None
        paired_platform = None
        if self._paired_registry is not None:
            paired_platform = self._paired_registry.platform_for_viewbox(
                getattr(cursor, "viewbox", None)
            )
        return self._cell_hover_status(
            coords,
            paired_platform=paired_platform,
        ), ""

    def _cell_hover_status(
        self,
        position,
        *,
        paired_platform: str | None = None,
    ) -> dict[str, str]:
        """Build the plain-text status dictionary for one world position."""
        coords = np.asarray(position, dtype=float).ravel()
        y_um, x_um = float(coords[-2]), float(coords[-1])
        coords_text = f"x: {x_um:,.2f} µm, y: {y_um:,.2f} µm"
        if self._paired_session is not None:
            return self._paired_cell_hover_status(
                x_um,
                y_um,
                coords_text,
                platform=paired_platform,
            )
        value_text = "No cell"
        if self._cell_inspector_pickable():
            shape_key = self._cell_inspector_shape_key()
            if shape_key is not None:
                try:
                    gdf = self._active_sdata.shapes[shape_key]
                    picked = pick_cell_at_point(gdf, x_um, y_um)
                except Exception as exc:
                    log.debug("Cell hover failed: %s", exc)
                    picked = None
                if picked is not None:
                    cell_id = picked[0]
                    annotation = self._cell_type_annotation_for_cell(
                        str(self.active_dataset), cell_id, load=False
                    )
                    broad = str(annotation.get("broad_cell_type", "Unannotated"))
                    fine = str(annotation.get("fine_cell_type", "Unannotated"))
                    value_text = (
                        f"Cell {cell_id} • Broad: {broad} • Fine: {fine}"
                    )
        return {
            "coordinates": f"{coords_text} • {value_text}",
            "coords": coords_text,
            "layer_base": "Cell",
            "layer_name": "Cell",
            "plugin": "",
            "source_type": "",
            "value": value_text,
        }

    def _paired_cell_hover_status(
        self,
        x_um: float,
        y_um: float,
        coords_text: str,
        *,
        platform: str | None,
    ) -> dict[str, str]:
        """Report the hovered pane's cell, or both cells in stacked overlay."""
        session = self._paired_session
        platforms = (
            (str(platform).upper(),)
            if platform is not None
            else ("MERSCOPE", "XENIUM")
        )
        values: list[str] = []
        if session is not None:
            for dataset in platforms:
                segmentation = self._paired_pick_segmentation(dataset)
                if segmentation is None:
                    continue
                try:
                    picked = pick_cell_at_point(
                        session.sdata[dataset].shapes[segmentation.shape_key],
                        x_um,
                        y_um,
                    )
                except Exception as exc:
                    log.debug("%s paired cell hover failed: %s", dataset, exc)
                    picked = None
                if picked is None:
                    continue
                cell_id = picked[0]
                annotation = self._cell_type_annotation_for_cell(
                    dataset,
                    cell_id,
                    load=False,
                )
                broad = str(
                    annotation.get("broad_cell_type", "Unannotated")
                )
                fine = str(annotation.get("fine_cell_type", "Unannotated"))
                values.append(
                    f"{dataset} cell {cell_id} • Broad: {broad} • Fine: {fine}"
                )
        value_text = "; ".join(values) if values else "No cell"
        return {
            "coordinates": f"{coords_text} • {value_text}",
            "coords": coords_text,
            "layer_base": "Cell",
            "layer_name": "Cell",
            "plugin": "",
            "source_type": "",
            "value": value_text,
        }

    # -- Canvas overlays and startup visibility repair -------------------------
    def _force_canvas_redraw(self):
        """Request both VisPy and the native Qt canvas to paint again."""
        try:
            canvas = self.viewer.window._qt_viewer.canvas
        except Exception:
            return
        scene_canvas = getattr(canvas, "_scene_canvas", None)
        native = getattr(canvas, "native", None)
        try:
            scene_canvas.update()
        except Exception:
            pass
        try:
            native.update()
            native.repaint()
        except Exception:
            pass

    def _canvas_dock_layout_target(self):
        """Return the Qt dock-resize callback and dock used for canvas repair."""
        window = getattr(self.viewer, "window", None)
        main_window = getattr(window, "_qt_window", None)
        resize_docks = getattr(main_window, "resizeDocks", None)
        dock = self._viewer_controls_dock
        if dock is None:
            qt_viewer = getattr(window, "_qt_viewer", None)
            dock = getattr(qt_viewer, "dockLayerList", None)
        if resize_docks is None or dock is None:
            return None
        return resize_docks, dock

    def _nudge_canvas_dock_layout(self) -> bool:
        """Resize a side dock by one pixel and restore it on the next frame.

        This deliberately reproduces the user action known to reveal an
        otherwise blank VisPy canvas. Unlike calling ``resizeGL`` directly, a
        real ``QMainWindow.resizeDocks`` pass updates the Qt layout, native
        QOpenGLWidget geometry and VisPy viewport together.
        """
        if self._canvas_visibility_repair_active:
            return False
        target = self._canvas_dock_layout_target()
        if target is None:
            self._force_canvas_redraw()
            return False
        resize_docks, dock = target
        try:
            original_width = max(1, int(dock.width()))
            self._canvas_visibility_repair_active = True
            resize_docks([dock], [original_width + 1], Qt.Horizontal)
        except Exception:
            self._canvas_visibility_repair_active = False
            self._force_canvas_redraw()
            return False

        def restore():
            try:
                resize_docks([dock], [original_width], Qt.Horizontal)
            except Exception:
                pass
            finally:
                self._canvas_visibility_repair_active = False
                self._force_canvas_redraw()

        # Keep the one-pixel geometry for one frame so Qt cannot coalesce the
        # nudge and restore into a no-op layout pass.
        QTimer.singleShot(16, restore)
        return True

    def _schedule_canvas_visibility_repair(self, dataset_name: str | None = None):
        """Debounce a small series of post-load dock nudges for one dataset."""
        ds = str(dataset_name or self.active_dataset or "").upper()
        if not ds:
            return
        # Do not leave delayed callbacks retaining incomplete/headless viewers.
        # There is no layout event to reproduce without a real dock target, so
        # one immediate best-effort paint request is sufficient in that case.
        if self._canvas_dock_layout_target() is None:
            self._force_canvas_redraw()
            return
        self._canvas_visibility_repair_serial += 1
        serial = self._canvas_visibility_repair_serial

        def repair():
            if serial != self._canvas_visibility_repair_serial:
                return
            if self.active_dataset != ds:
                return
            self._nudge_canvas_dock_layout()

        # Immediate repair handles ordinary layer insertion. Delayed passes
        # cover asynchronous dask slicing/texture upload that completes after
        # the layer itself was added.
        for delay_ms in (0, 100, 500, 1500):
            QTimer.singleShot(delay_ms, repair)

    def install_canvas_overlays(self):
        """Attach the bottom-right scale bar and start tracking camera zoom.

        Best-effort: if the napari canvas widget can't be reached (headless / a
        future napari layout change) the scale bar is skipped without error.
        """
        native = self._canvas_native_widget()
        if native is not None:
            try:
                self._scale_bar = ScaleBarOverlay(native)
                self._update_scale_bar_visibility()
                self._canvas_resize_relay = _WidgetResizeRelay(self._on_canvas_geometry_changed)
                native.installEventFilter(self._canvas_resize_relay)
            except Exception as exc:
                log.debug("Scale bar overlay unavailable: %s", exc)
                self._scale_bar = None
        try:
            self.viewer.camera.events.zoom.connect(self._on_camera_zoom)
        except Exception as exc:
            log.debug("Could not connect camera zoom for overlays: %s", exc)
        self._on_camera_zoom()

    def _update_scale_bar_visibility(self):
        """Show the scale bar only after a dataset has loaded successfully."""
        if self._scale_bar is None:
            return
        visible = self.active_dataset is not None and self._active_sdata is not None
        self._scale_bar.setVisible(visible)
        if visible:
            self._scale_bar.raise_()

    def _canvas_native_widget(self):
        try:
            return self.viewer.window._qt_viewer.canvas.native
        except Exception:
            return None

    def _canvas_size_px(self) -> tuple[float, float] | None:
        try:
            size = self.viewer.window._qt_viewer.canvas.size
            w, h = float(size[0]), float(size[1])
            if w > 0 and h > 0:
                return (w, h)
        except Exception:
            pass
        native = self._canvas_native_widget()
        if native is not None:
            try:
                w, h = float(native.width()), float(native.height())
                if w > 0 and h > 0:
                    return (w, h)
            except Exception:
                pass
        return None

    def _um_per_canvas_px(self) -> float | None:
        camera = getattr(self.viewer, "camera", None)
        zoom = float(getattr(camera, "zoom", 0.0) or 0.0) if camera is not None else 0.0
        return (1.0 / zoom) if zoom > 0 else None

    def _on_canvas_geometry_changed(self):
        if self._scale_bar is not None:
            self._scale_bar.reposition()
        self._on_camera_zoom()

    def _on_camera_zoom(self, *_):
        um_per_px = self._um_per_canvas_px()
        if self._scale_bar is not None:
            self._scale_bar.set_um_per_px(um_per_px)
        self._apply_label_zoom_interpolation(um_per_px)
        if um_per_px:
            for outline in self._roi_outline_layers():
                try:
                    outline.edge_width = ROI_OUTLINE_CANVAS_PX * um_per_px
                except Exception as exc:
                    log.debug("Could not rescale the region outline: %s", exc)

    def _apply_label_zoom_interpolation(self, um_per_px: float | None = None):
        """Keep outline filtering stable while the camera moves and zooms."""
        mode = str(getattr(self.args, "label_interpolation", "nearest"))
        for layer in list(self.viewer.layers):
            name = str(getattr(layer, "name", ""))
            identity = layer_identity_from_layer(layer)
            is_segmentation = name.startswith("Segmentation | ") or (
                identity is not None and identity.role == "segmentation"
            )
            if is_segmentation and hasattr(layer, "interpolation2d"):
                try:
                    if layer.interpolation2d != mode:
                        layer.interpolation2d = mode
                except Exception:
                    pass

    def set_shape_keys_callback(self, fn):
        self._shape_keys_callback = fn

    def set_loaded_shape_keys_callback(self, fn):
        self._loaded_shape_keys_callback = fn

    def set_image_entries_callback(self, fn):
        self._image_entries_callback = fn

    def set_loaded_image_entries_callback(self, fn):
        self._loaded_image_entries_callback = fn

    def set_datasets_changed_callback(self, fn):
        self._datasets_changed_callback = fn

    def set_paired_view_mode_callback(self, fn):
        self._paired_view_mode_callback = fn

    def set_dataset_capabilities_callback(self, fn):
        self._dataset_capabilities_callback = fn

    def _unsupported_tool_reason(self, ds: str | None, tool: str) -> str | None:
        """Why ``tool`` ('cortical_depth', 'object_annotations' or 'pciseq') is off for ``ds``."""
        spec = self._dataset_platform_spec(ds)
        if spec is None:
            return None
        if tool == "cortical_depth" and not spec.supports_cortical_depth:
            return (
                f"Cortical-depth annotations are not available for {spec.display_name} "
                "stores yet: their export is defined for MERSCOPE and Xenium datasets."
            )
        if tool == "object_annotations" and not spec.supports_object_annotations:
            return (
                f"Distance-from-object annotations are not available for {spec.display_name} "
                "stores yet: their export is defined for MERSCOPE and Xenium datasets."
            )
        if tool == "pciseq" and not spec.supports_pciseq:
            return (
                f"pciSeq cell types are not available for {spec.display_name} stores yet: "
                "the pciSeq export is defined for MERSCOPE and Xenium datasets."
            )
        return None

    def _publish_dataset_capabilities(self) -> None:
        """Tell the control panel which per-platform tools the active dataset supports."""
        callback = getattr(self, "_dataset_capabilities_callback", None)
        if callback is None:
            return
        ds = self.active_dataset
        cortical = self._unsupported_tool_reason(ds, "cortical_depth")
        objects = self._unsupported_tool_reason(ds, "object_annotations")
        callback(
            cortical_depth=cortical is None,
            object_annotations=objects is None,
            cortical_depth_reason=cortical or "",
            object_annotations_reason=objects or "",
        )

    def set_paired_dataset_loaded_callback(self, fn):
        self._paired_dataset_loaded_callback = fn

    def set_registration_widget(self, widget):
        self._registration_widget = widget
        self._registration.set_widget(widget)

    def set_registration_dataset_loaded_callback(self, fn):
        self._registration_dataset_loaded_callback = fn

    def set_registration_mode_callback(self, fn):
        self._registration_mode_callback = fn

    def set_registration_tab_callback(self, fn):
        self._registration_tab_callback = fn

    def set_cellpose_value_options_callback(self, fn):
        self._cellpose_value_options_callback = fn

    def _set_status(self, text: str):
        if self._status_callback is not None:
            self._status_callback(text)

    def set_progress_value_callback(self, fn):
        """``fn(key, done, total, text, unit)``: determinate counts (any thread)."""
        self._progress_value_callback = fn

    def _progress_reporter(self) -> ProgressReporter:
        reporter = getattr(self, "_progress_reporter_obj", None)
        if reporter is None:
            # Built lazily: some tests make controllers without __init__.
            reporter = ProgressReporter(self._emit_progress_value)
            self._progress_reporter_obj = reporter
        return reporter

    def _emit_progress_value(self, key: str, done: int, total: int, text: str, unit: str) -> None:
        callback = getattr(self, "_progress_value_callback", None)
        if callback is not None:
            callback(key, done, total, text, unit)

    def _begin_progress(
        self, key: str, text: str, total: int | None = None, *, status: bool = True, unit: str = ""
    ):
        """Mark a loading stage as active (shows the bar + stage text).

        With ``total`` the bar starts determinate at 0; otherwise it is busy
        until the first :meth:`_report_progress`.  ``status=False`` leaves the
        status line alone (a quiet stage, e.g. a background read).
        """
        if status:
            self._set_status(text)
        self._progress_reporter().begin(str(key))
        if self._progress_callback is not None:
            self._progress_callback(str(key), str(text), True)
        if total is not None and int(total) > 0:
            self._report_progress(key, 0, int(total), unit=unit, force=True)

    def _report_progress(
        self, key: str, done: int, total: int, text: str | None = None, unit: str = "", *, force: bool = False
    ) -> None:
        """Report ``done`` of ``total`` for a stage; safe from any thread, throttled.

        ``text`` (optional) replaces the stage text while this phase runs;
        ``total <= 0`` turns the stage back into a busy bar showing ``text``.
        """
        self._progress_reporter().report(str(key), done, total, text, unit, force=force)

    def _end_progress(self, key: str):
        """Mark a loading stage as finished (hides the bar when idle)."""
        self._progress_reporter().end(str(key))
        if self._progress_callback is not None:
            self._progress_callback(str(key), "", False)

    def _reset_progress(self):
        """Clear all loading stages (e.g. when switching datasets)."""
        keys = ["dataset", "images", "masks", "transcripts", GENE_LAYERS_PROGRESS_KEY,
                ATERA_GENES_PROGRESS_KEY, ATERA_VIEWPORT_PROGRESS_KEY, REGISTRATION_PROGRESS_KEY]
        keys.extend(sorted(getattr(self, "_registration_progress_keys", ())))
        for key in dict.fromkeys(keys):
            self._end_progress(key)
        self._progress_reporter().reset()
        if hasattr(self, "_registration_progress_keys"):
            self._registration_progress_keys.clear()

    def _begin_task_token(self, kind: str, key: tuple) -> Event | None:
        """Return a fresh cooperative-cancellation token, or None for a duplicate."""
        kind = str(kind)
        if self._task_keys.get(kind) == tuple(key):
            token = self._task_cancel_events.get(kind)
            if token is not None and not token.is_set():
                return None
        previous = self._task_cancel_events.get(kind)
        if previous is not None:
            previous.set()
        token = Event()
        self._task_cancel_events[kind] = token
        self._task_keys[kind] = tuple(key)
        return token

    def _finish_task_token(self, kind: str, token: Event) -> None:
        if self._task_cancel_events.get(str(kind)) is token:
            self._task_cancel_events.pop(str(kind), None)
            self._task_keys.pop(str(kind), None)

    def _cancel_background_tasks(self) -> None:
        """Cooperatively cancel every dataset-bound build before activation."""
        self._cancel_dataset_background_tasks()
        registration = self._registration_controller()
        if registration is not None:
            registration.cancel_background()
        self._cancel_registration_workers()

    def _cancel_dataset_background_tasks(self) -> None:
        """Cancel the dataset-bound builders (not the registration controller's own work)."""
        # Lazy Atera reads (per-gene and viewport kinds) stop and drop results.
        self._atera_cancel_all()
        for token in list(self._task_cancel_events.values()):
            token.set()
        self._task_cancel_events.clear()
        self._task_keys.clear()
        for worker in (
            self._image_build_worker,
            self._label_build_worker,
            self._gene_build_worker,
            self._cellpose_value_worker,
            self._cell_type_worker,
        ):
            try:
                if worker is not None:
                    worker.quit()
            except Exception:
                pass
        for worker in list(self._cell_annotation_workers.values()):
            try:
                worker.quit()
            except Exception:
                pass
        self._cell_annotation_workers.clear()
        self._image_build_generation += 1
        self._label_build_generation += 1
        self._gene_build_generation += 1
        self._cellpose_value_generation += 1
        self._cell_type_generation += 1

    def _raise_if_task_cancelled(
        self, cancel_check=None, expected_dataset: str | None = None
    ) -> None:
        if cancel_check is not None and bool(cancel_check()):
            raise RuntimeError("Background task cancelled")
        if expected_dataset is not None and self.active_dataset != str(expected_dataset).upper():
            raise RuntimeError("Background task belongs to an inactive dataset")

    def _publish_shape_keys(self):
        if self._shape_keys_callback is not None:
            self._shape_keys_callback(list(self._segmentation_keys))

    def _segmentation_key_is_loaded(self, shape_key: str) -> bool:
        """True if any layer for this segmentation key is currently present."""
        if self._paired_session is not None:
            return str(shape_key) in self._paired_session.loaded_segmentations
        if self.active_dataset is None:
            return False
        ds = self.active_dataset
        candidates = (
            make_layer_name(ds, self._segmentation_layer_type(), shape_key),
            make_layer_name(ds, "labels", shape_key),
            make_layer_name(ds, "labels", self._label_key_for_shape_key(shape_key)),
        )
        return any(self._get_layer_by_name(name) is not None for name in candidates)

    def _publish_loaded_segmentation_keys(self):
        if self._loaded_shape_keys_callback is None:
            return
        loaded = [k for k in self._segmentation_keys if self._segmentation_key_is_loaded(k)]
        self._loaded_shape_keys_callback(loaded)

    def _enumerate_image_channels(self) -> list[tuple[str, str]]:
        """List (image_key, channel) pairs for every image element.

        Both MERSCOPE (``MERSCOPE_z_projection``) and Xenium (``morphology_focus``
        et al.) store images as SpatialData image elements with a ``c`` channel
        coordinate, so channel names come from the same ``channel_labels`` path.
        """
        images_sdata = self._active_images_sdata
        return self._enumerate_image_channels_for(images_sdata)

    def _publish_image_entries(self):
        if self._image_entries_callback is None:
            return
        entries = self._image_channels
        # Disambiguate identical channel names that appear under >1 image key.
        counts: dict[str, int] = {}
        for _key, channel in entries:
            counts[channel] = counts.get(channel, 0) + 1
        display = [
            (channel if counts.get(channel, 0) <= 1 else f"{image_key}: {channel}", image_key, channel)
            for image_key, channel in entries
        ]
        self._image_entries_callback(display)

    def _publish_loaded_image_entries(self):
        if self._loaded_image_entries_callback is None:
            return
        if self._paired_session is not None:
            loaded = [
                (slot.key, slot.label)
                for slot in self._paired_session.image_slots
                if slot.key in self._paired_session.loaded_image_slots
            ]
            self._loaded_image_entries_callback(loaded)
            return
        ds = self.active_dataset
        loaded = [
            (image_key, channel)
            for image_key, channel in self._image_channels
            if ds is not None and self._get_layer_by_name(make_layer_name(ds, "image", image_key, channel)) is not None
        ]
        self._loaded_image_entries_callback(loaded)

    def _publish_cellpose_value_options(self):
        if self._cellpose_value_options_callback is None:
            return
        if self._paired_session is not None:
            self._cellpose_value_options_callback([], [], False)
            return
        if self.active_dataset is None:
            self._cellpose_value_options_callback([], [], False)
            return

        session = self._dataset_sessions.get(self.active_dataset)
        if session is not None:
            self._cellpose_value_options_callback(
                list(session.cellpose_channels),
                list(session.cellpose_statistics),
                bool(session.cellpose_values_available),
            )
            return

        try:
            quantification = self._dataset_quantification(self.active_dataset)
            if quantification is None:
                self._cellpose_value_options_callback([], [], False)
                return
            cfg = self.datasets[self.active_dataset]
            features = cellpose_quantification_features(cfg.zarr_path, quantification.table_key)
            channels = sorted(set(cellpose_quantification_channel_labels(features)))
            statistic_order = ["min", "median", "mean", "max", "iqr"]
            statistics = sorted(
                {feature.statistic for feature in features},
                key=lambda value: (0, statistic_order.index(value)) if value in statistic_order else (1, value),
            )
            self._cellpose_value_options_callback(channels, statistics, True)
        except Exception as exc:
            log.warning("[%s] Could not inspect Cellpose value table (%s)", self.active_dataset, exc)
            self._cellpose_value_options_callback([], [], False)

    def _segmentation_source(self) -> str:
        return "labels" if str(self.args.segmentation_source).lower() == "labels" else "shapes"

    def _segmentation_layer_type(self) -> str:
        return "labels" if self._segmentation_source() == "labels" else "shapes"

    def _segmentation_unit_name(self) -> str:
        return "labels" if self._segmentation_source() == "labels" else "polygons"

    def _clear_layers(self):
        self._clear_gene_inspector_states()
        for layer in list(self.viewer.layers):
            self.viewer.layers.remove(layer)

    @staticmethod
    def _config_platform(ds: str, cfg: DatasetConfig | None) -> str:
        """Registry platform a dataset is opened as (its config's, else the dataset name)."""
        platform = getattr(cfg, "platform", None) if cfg is not None else None
        return str(platform or ds or "").upper()

    def _dataset_platform_spec(self, ds: str | None):
        """Registry spec for dataset ``ds`` (``None`` for unknown/test names)."""
        if ds is None:
            return None
        cfg = (self.datasets or {}).get(str(ds).upper()) if isinstance(self.datasets, dict) else None
        return find_platform_spec(self._config_platform(str(ds), cfg))

    def _dataset_quantification(self, ds: str | None) -> MaskQuantification | None:
        """The per-cell image-statistics table of standalone dataset ``ds``.

        Taken from the prepared session when there is one, otherwise discovered
        from the store (Cellpose first, then any ``mask_image_quantification``).
        """
        if ds is None:
            return None
        key = str(ds).upper()
        session = getattr(self, "_dataset_sessions", {}).get(key)
        if session is not None and getattr(session, "config", None) is not None:
            if session.cellpose_values_available:
                return session.quantification or (
                    discover_mask_quantification(session.config.zarr_path)
                )
            return None
        cfg = (self.datasets or {}).get(key) if isinstance(self.datasets, dict) else None
        return discover_mask_quantification(getattr(cfg, "zarr_path", None))

    def _uses_lazy_cell_queries(self, ds: str | None) -> bool:
        """Whether ``ds`` must never build eager transcript groups or whole-store cell scans."""
        spec = self._dataset_platform_spec(ds)
        return bool(spec is not None and spec.lazy_transcripts)

    def _eager_cell_index_wanted(self, ds: str | None, assignment_col: str | None) -> bool:
        """Whether an eager transcript build of ``ds`` also builds the per-cell index.

        Only with an assignment column, and never for a lazy platform (Atera),
        whose cells are served by exact per-cell reads instead.
        """
        return assignment_col is not None and not self._uses_lazy_cell_queries(ds)

    def _resolve_optional_transform_paths(self, ds: str, cfg: DatasetConfig) -> tuple[Path | None, Path | None]:
        """Resolve optional transform/spec paths from explicit args or common defaults.

        MERSCOPE: an existing explicit CSV wins, then a CSV inside the zarr, then
        one beside it. ``None`` lets :func:`resolve_dataset_mask_affine` fall
        back to the store's own ``merscope_cell_boundaries`` transform.

        Spec-file platforms (XENIUM, ATERA): the explicit spec path wins
        (``spec_path``, or ``xenium_spec_path`` for XENIUM), else
        :func:`find_spec_path` looks in the zarr and then beside it. Returns
        ``(merscope_transform_path, spec_path)``.
        """
        platform = self._config_platform(ds, cfg)
        spec = find_platform_spec(platform)
        merscope_transform_path = cfg.merscope_transform_path
        spec_path = getattr(cfg, "spec_path", None)
        if spec_path is None and (spec is None or spec.name == XENIUM):
            spec_path = cfg.xenium_spec_path
        xenium_spec_path = spec_path

        if spec is not None and spec.pixel_transform == PIXEL_TRANSFORM_MERSCOPE_AFFINE:
            if merscope_transform_path is not None and not Path(merscope_transform_path).exists():
                log.warning(
                    "[MERSCOPE] Transform file %s does not exist; looking beside the zarr instead.",
                    merscope_transform_path,
                )
                merscope_transform_path = None
            if merscope_transform_path is None:
                for candidate in merscope_transform_csv_candidates(cfg.zarr_path):
                    if candidate.exists():
                        merscope_transform_path = candidate
                        break

        if (
            spec is not None
            and spec.pixel_transform == PIXEL_TRANSFORM_SPEC_FILE
            and xenium_spec_path is None
        ):
            xenium_spec_path = find_spec_path(cfg.zarr_path, spec.name)

        return merscope_transform_path, xenium_spec_path

    def _resolve_dataset_pixel_transform(
        self, ds: str, cfg: DatasetConfig
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Pixel->micron transform used to place this dataset's images and labels."""
        ms_tf_path, spec_path = self._resolve_optional_transform_paths(ds, cfg)
        platform = self._config_platform(ds, cfg)
        return resolve_dataset_mask_affine(
            platform if find_platform_spec(platform) is not None else ds,
            merscope_transform_path=ms_tf_path,
            spec_path=spec_path,
            zarr_path=cfg.zarr_path,
        )

    def _remove_layer_by_name(self, layer_name: str):
        """Remove a layer by exact name if present."""
        for layer in list(self.viewer.layers):
            if str(layer.name) == str(layer_name):
                self.viewer.layers.remove(layer)
                return

    def _get_layer_by_name(self, layer_name: str):
        """Return a layer by exact name when present."""
        for layer in list(self.viewer.layers):
            if str(layer.name) == str(layer_name):
                return layer
        return None

    def _remove_layers_by_prefix(self, prefix: str):
        names = [str(layer.name) for layer in self.viewer.layers]
        for layer_name in matching_layer_names(names, prefix):
            self._remove_layer_by_name(layer_name)

    def _cortical_depth_layer_name(self, ds: str, role: str) -> str:
        return make_layer_name(ds, CORTICAL_DEPTH_LAYER_TYPE, role)

    def _find_cortical_depth_annotation_layer(self, ds: str, role: str):
        ds = str(ds).upper()
        role = str(role)
        expected_name = self._cortical_depth_layer_name(ds, role)
        for layer in self.viewer.layers:
            metadata = getattr(layer, "metadata", {}) or {}
            if metadata.get("cortical_depth_dataset") == ds and metadata.get("cortical_depth_role") == role:
                return layer
        return self._get_layer_by_name(expected_name)

    def _ensure_cortical_depth_annotation_layer(self, ds: str, role: str):
        ds = str(ds).upper()
        role = str(role)
        layer = self._find_cortical_depth_annotation_layer(ds, role)
        if layer is None:
            spec = CORTICAL_DEPTH_ROLE_SPECS[role]
            shape_type = "path" if spec.geometry_kind == "line" else "polygon"
            feature_kwargs = {}
            if role in CORTICAL_DEPTH_PIECE_ROLES:
                feature_kwargs = {
                    "features": {CORTICAL_DEPTH_PIECE_ID_PROPERTY: []},
                    "feature_defaults": {
                        CORTICAL_DEPTH_PIECE_ID_PROPERTY: [self._current_cortical_depth_piece_id]
                    },
                    "property_choices": {
                        CORTICAL_DEPTH_PIECE_ID_PROPERTY: [self._current_cortical_depth_piece_id]
                    },
                }
            layer = self.viewer.add_shapes(
                data=[],
                ndim=2,
                shape_type=shape_type,
                name=self._cortical_depth_layer_name(ds, role),
                edge_color=CORTICAL_DEPTH_LAYER_COLORS[role],
                face_color=CORTICAL_DEPTH_FILL_COLORS[role],
                edge_width=max(1.5, float(self.args.shape_edge_width) * 2.0),
                visible=True,
                **feature_kwargs,
            )
            layer.events.data.connect(self._forget_atlas_context_without_shapes)
            if role in CORTICAL_DEPTH_PIECE_ROLES:
                layer.events.mode.connect(self._use_current_piece_for_new_shapes)
        metadata = getattr(layer, "metadata", None)
        if metadata is None:
            metadata = {}
            layer.metadata = metadata
        metadata["cortical_depth_dataset"] = ds
        metadata["cortical_depth_role"] = role
        metadata["cortical_depth_geojson_role"] = CORTICAL_DEPTH_ROLE_SPECS[role].geojson_role
        if role in CORTICAL_DEPTH_PIECE_ROLES:
            self._set_layer_current_piece(layer, self._current_cortical_depth_piece_id)
        return layer

    def _annotation_layer_shapes(self, layer) -> list[np.ndarray]:
        if layer is None:
            return []
        data = getattr(layer, "data", [])
        if data is None:
            return []
        if isinstance(data, np.ndarray) and data.ndim == 2:
            return [np.asarray(data, dtype=float)]
        return [np.asarray(shape, dtype=float) for shape in list(data)]

    def _annotation_layer_shape_inputs(self, layer, role: str) -> list[CorticalDepthShapeInput]:
        shapes = self._annotation_layer_shapes(layer)
        if role not in CORTICAL_DEPTH_PIECE_ROLES:
            # napari leaves out the closing vertex of a shape drawn as a polygon.
            kinds = list(getattr(layer, "shape_type", []))
            kinds += ["path"] * (len(shapes) - len(kinds))
            return [
                CorticalDepthShapeInput(data=shape if kind in ("path", "line") else np.vstack([shape, shape[:1]]))
                for shape, kind in zip(shapes, kinds, strict=True)
            ]
        piece_ids = self._layer_piece_ids(layer, len(shapes))
        return [
            CorticalDepthShapeInput(data=shape, tissue_piece_id=piece_ids[idx])
            for idx, shape in enumerate(shapes)
        ]

    def _layer_piece_ids(self, layer, n_shapes: int) -> list[str]:
        if layer is None or n_shapes <= 0:
            return []
        fallback = self._current_cortical_depth_piece_id or CORTICAL_DEPTH_DEFAULT_PIECE_ID
        try:
            features = getattr(layer, "features", None)
            if features is not None and CORTICAL_DEPTH_PIECE_ID_PROPERTY in features:
                values = list(features[CORTICAL_DEPTH_PIECE_ID_PROPERTY])
                out = [str(value).strip() or fallback for value in values[:n_shapes]]
                if len(out) < n_shapes:
                    out.extend([fallback] * (n_shapes - len(out)))
                return out
        except Exception:
            pass
        return [fallback] * n_shapes

    def _use_current_piece_for_new_shapes(self, event):
        # Selecting a shape makes napari give its piece to the next new shape.
        if str(event.mode).startswith("add"):
            self._set_layer_current_piece(event.source, self._current_cortical_depth_piece_id)

    def _set_layer_current_piece(self, layer, piece_id: str):
        if layer is None:
            return
        piece_id = str(piece_id).strip() or CORTICAL_DEPTH_DEFAULT_PIECE_ID
        try:
            choices = getattr(layer, "property_choices", {}) or {}
            existing = list(choices.get(CORTICAL_DEPTH_PIECE_ID_PROPERTY, []))
            if piece_id not in [str(value) for value in existing]:
                existing.append(piece_id)
            choices[CORTICAL_DEPTH_PIECE_ID_PROPERTY] = existing
            layer.property_choices = choices
        except Exception:
            pass
        try:
            # Without the block, napari also relabels the selected shapes.
            with layer.block_update_properties():
                layer.current_properties = {CORTICAL_DEPTH_PIECE_ID_PROPERTY: [piece_id]}
        except Exception:
            pass

    def _collect_cortical_depth_annotations(self, ds: str) -> tuple[dict[str, list[np.ndarray]], dict[str, str]]:
        ds = str(ds).upper()
        layers_by_role: dict[str, list[np.ndarray]] = {}
        layer_names: dict[str, str] = {}
        for role in CORTICAL_DEPTH_ROLE_ORDER:
            layer = self._find_cortical_depth_annotation_layer(ds, role)
            layers_by_role[role] = self._annotation_layer_shape_inputs(layer, role)
            if layer is not None:
                layer_names[role] = str(layer.name)
        return layers_by_role, layer_names

    def create_cortical_depth_annotation_layers(self, dataset_name: str):
        reason = self._unsupported_tool_reason(dataset_name, "cortical_depth")
        if reason is not None:
            self._set_status(reason)
            return
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return
        ds = self.active_dataset
        first_layer = None
        created = 0
        for role in CORTICAL_DEPTH_ROLE_ORDER:
            before = self._find_cortical_depth_annotation_layer(ds, role)
            layer = self._ensure_cortical_depth_annotation_layer(ds, role)
            if first_layer is None:
                first_layer = layer
            if before is None:
                created += 1
        if first_layer is not None:
            try:
                self.viewer.layers.selection.active = first_layer
                first_layer.mode = "add_path"
            except Exception:
                pass
        self._set_status(f"{ds} cortical-depth drawing layers ready ({created} created).")

    def find_atlas_file(self, dataset_name: str, name: str) -> Path | None:
        """Return an output of MerXen's atlas registration for a dataset."""
        config = self.datasets.get(str(dataset_name).upper())
        return None if config is None else find_atlas_file(config.zarr_path, name)

    def load_cortical_depth_annotations(self, dataset_name: str, path: Path) -> int:
        """Load pia, white-matter and ribbon shapes into the drawing layers.

        Refuses to replace shapes that are already drawn.
        """
        reason = self._unsupported_tool_reason(dataset_name, "cortical_depth")
        if reason is not None:
            raise RuntimeError(reason)
        if not self._ensure_dataset_is_active(dataset_name):
            raise RuntimeError(f"Could not activate dataset {dataset_name}.")
        ds = self.active_dataset
        shapes, context = read_cortical_depth_annotation_geojson(path)
        drawn, _names = self._collect_cortical_depth_annotations(ds)
        if any(drawn.values()):
            raise RuntimeError(
                "The drawing layers already hold shapes. Export or delete them before loading others."
            )
        loaded = 0
        first_piece = None
        for role in CORTICAL_DEPTH_ROLE_ORDER:
            layer = self._ensure_cortical_depth_annotation_layer(ds, role)
            items = shapes[role]
            if not items:
                continue
            kind = "path" if CORTICAL_DEPTH_ROLE_SPECS[role].geometry_kind == "line" else "polygon"
            layer.add([item.data for item in items], shape_type=kind, edge_width=ATLAS_EDGE_WIDTH_UM)
            if role in CORTICAL_DEPTH_PIECE_ROLES:
                pieces = [item.tissue_piece_id or CORTICAL_DEPTH_DEFAULT_PIECE_ID for item in items]
                layer.features = pd.DataFrame({CORTICAL_DEPTH_PIECE_ID_PROPERTY: pieces})
                first_piece = first_piece or pieces[0]
            loaded += len(items)
        if first_piece is not None:
            self.set_cortical_depth_current_piece(ds, first_piece)
        self._atlas_context_features[ds] = (self.datasets[ds].zarr_path, context)
        # A layer can also be deleted whole; connecting twice has no effect.
        self.viewer.layers.events.removed.connect(self._forget_atlas_context_without_shapes)
        self._set_status(f"{ds} loaded {loaded} cortical-depth shapes from {path}. Edit them and export.")
        return loaded

    def cortical_depth_pieces(self, dataset_name: str) -> tuple[list[str], str]:
        """Return the piece IDs of the drawn shapes and the current piece ID."""
        ds = str(dataset_name).upper()
        piece_ids: set[str] = set()
        for role in CORTICAL_DEPTH_PIECE_ROLES:
            layer = self._find_cortical_depth_annotation_layer(ds, role)
            piece_ids.update(self._layer_piece_ids(layer, len(self._annotation_layer_shapes(layer))))
        return sorted(piece_ids), self._current_cortical_depth_piece_id

    def _forget_atlas_context_without_shapes(self, _event=None) -> None:
        """Drop the atlas outlines once all shapes they were loaded with are gone.

        They are not drawn, so the user could not see that the outlines of a
        discarded match are still exported with newly drawn lines.
        """
        for ds in list(self._atlas_context_features):
            shapes_by_role, _names = self._collect_cortical_depth_annotations(ds)
            if not any(shapes_by_role.values()):
                del self._atlas_context_features[ds]

    def _atlas_context(self, ds: str) -> list[dict]:
        """Return the atlas outlines loaded with the lines of the current store."""
        store, features = self._atlas_context_features.get(ds, (None, []))
        config = self.datasets.get(ds)
        return features if config is not None and config.zarr_path == store else []

    def show_atlas_regions(self, dataset_name: str, path: Path, level: str) -> int:
        """Draw the borders of the atlas regions as one layer that can be hidden."""
        reason = self._unsupported_tool_reason(dataset_name, "cortical_depth")
        if reason is not None:
            raise RuntimeError(reason)
        if not self._ensure_dataset_is_active(dataset_name):
            raise RuntimeError(f"Could not activate dataset {dataset_name}.")
        ds = self.active_dataset
        regions = read_atlas_region_geojson(path)
        name = make_layer_name(ds, ATLAS_REGIONS_LAYER_TYPE, "borders")
        self._remove_layer_by_name(name)
        labels = [
            acronym if area >= ATLAS_LABEL_MIN_AREA_UM2 and not acronym.endswith("unassigned") else ""
            for acronym, area in zip(regions.acronyms, regions.areas)
        ]
        layer = self.viewer.add_shapes(
            data=regions.rings,
            shape_type="polygon",
            name=name,
            edge_color=lighten_colors(regions.colors),
            face_color="transparent",
            edge_width=ATLAS_EDGE_WIDTH_UM,
            features=pd.DataFrame({"region": regions.names, "acronym": regions.acronyms, "label": labels}),
            text={"string": "{label}", "size": 9, "color": "white"},
            metadata={"atlas_dataset": ds, "atlas_level": str(level), "atlas_source": str(path)},
        )
        layer.editable = False
        flagged = self._show_flagged_areas(ds, Path(path).with_name(ATLAS_FLAGGED_AREAS_NAME))
        note = f" {flagged} area(s) in red were left out." if flagged else ""
        self._set_status(f"{ds} shows {len(regions.rings)} {level} borders of the Allen CCF.{note}")
        return len(regions.rings)

    def _show_flagged_areas(self, ds: str, path: Path) -> int:
        """Draw the tissue the atlas registration left out, with its reason."""
        name = make_layer_name(ds, ATLAS_FLAGGED_LAYER_TYPE, "areas")
        self._remove_layer_by_name(name)
        rings, reasons = read_flagged_area_geojson(path) if path.is_file() else ([], [])
        if not rings:
            return 0
        layer = self.viewer.add_shapes(
            data=rings,
            shape_type="polygon",
            name=name,
            edge_color=ATLAS_FLAGGED_COLOR,
            face_color=ATLAS_FLAGGED_FILL_COLOR,
            edge_width=ATLAS_EDGE_WIDTH_UM,
            features=pd.DataFrame({"reason": reasons, "label": [reason.replace("_", " ") for reason in reasons]}),
            text={"string": "{label}", "size": 9, "color": ATLAS_FLAGGED_COLOR},
            metadata={"atlas_dataset": ds, "atlas_source": str(path)},
        )
        layer.editable = False
        return len(rings)

    def set_cortical_depth_current_piece(self, dataset_name: str, piece_id: str):
        self._current_cortical_depth_piece_id = str(piece_id).strip() or CORTICAL_DEPTH_DEFAULT_PIECE_ID
        ds = str(dataset_name).upper()
        for role in CORTICAL_DEPTH_PIECE_ROLES:
            layer = self._find_cortical_depth_annotation_layer(ds, role)
            self._set_layer_current_piece(layer, self._current_cortical_depth_piece_id)

    def apply_cortical_depth_piece_to_selection(self, dataset_name: str, piece_id: str) -> int:
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return 0
        ds = self.active_dataset
        piece_id = str(piece_id).strip() or CORTICAL_DEPTH_DEFAULT_PIECE_ID
        changed = 0
        for role in CORTICAL_DEPTH_PIECE_ROLES:
            layer = self._find_cortical_depth_annotation_layer(ds, role)
            if layer is None:
                continue
            self._set_layer_current_piece(layer, piece_id)
            selected = sorted(int(idx) for idx in getattr(layer, "selected_data", set()) or set())
            if not selected:
                continue
            features = getattr(layer, "features", None)
            if features is None:
                continue
            features = features.copy()
            if CORTICAL_DEPTH_PIECE_ID_PROPERTY not in features:
                features[CORTICAL_DEPTH_PIECE_ID_PROPERTY] = [self._current_cortical_depth_piece_id] * len(features)
            for idx in selected:
                if 0 <= idx < len(features):
                    features.iloc[idx, features.columns.get_loc(CORTICAL_DEPTH_PIECE_ID_PROPERTY)] = piece_id
                    changed += 1
            layer.features = features
            # New features reset the piece of the next new shape.
            self._set_layer_current_piece(layer, piece_id)
        self._current_cortical_depth_piece_id = piece_id
        self._set_status(f"{ds} applied {piece_id} to {changed} selected annotation shape(s).")
        return changed

    def validate_cortical_depth_annotations(self, dataset_name: str):
        if not self._ensure_dataset_is_active(dataset_name):
            empty = build_cortical_depth_annotation_geojson({}, dataset=str(dataset_name).upper())
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return empty
        ds = self.active_dataset
        layers_by_role, layer_names = self._collect_cortical_depth_annotations(ds)
        result = build_cortical_depth_annotation_geojson(
            layers_by_role,
            layer_names=layer_names,
            dataset=ds,
            context_features=self._atlas_context(ds) if any(layers_by_role.values()) else (),
        )
        feature_count = len(result.geojson.get("features", []))
        atlas_note = self._atlas_outlines_note(result)
        if result.ok:
            self._set_status(
                f"{ds} cortical-depth annotations valid: features={feature_count}, "
                f"warnings={len(result.warnings)}{atlas_note}."
            )
        else:
            self._set_status(
                f"{ds} cortical-depth annotations invalid: errors={len(result.errors)}, "
                f"warnings={len(result.warnings)}{atlas_note}."
            )
        return result

    @staticmethod
    def _atlas_outlines_note(result: CorticalDepthAnnotationExport) -> str:
        return ", atlas outlines included" if result.has_atlas_outlines else ""

    def export_cortical_depth_annotations(self, dataset_name: str, path: Path, *, allow_invalid: bool = False):
        result = self.validate_cortical_depth_annotations(dataset_name)
        if not result.ok and not allow_invalid:
            return result
        path = Path(path)
        write_cortical_depth_annotation_geojson(
            path,
            result,
            allow_invalid=allow_invalid,
            include_validation_report=allow_invalid,
        )
        if allow_invalid and not result.ok:
            self._set_status(
                f"{str(dataset_name).upper()} exported validation-failed cortical-depth annotations to {path} "
                f"(errors={len(result.errors)}, warnings={len(result.warnings)}{self._atlas_outlines_note(result)})."
            )
        else:
            self._set_status(
                f"{str(dataset_name).upper()} exported cortical-depth annotations to {path} "
                f"(features={len(result.geojson.get('features', []))}, "
                f"warnings={len(result.warnings)}{self._atlas_outlines_note(result)})."
            )
        return result

    def export_separate_cortical_depth_annotations(self, dataset_name: str, output_dir: Path):
        result = self.validate_cortical_depth_annotations(dataset_name)
        if not result.ok:
            return result
        ds = str(dataset_name).upper()
        written = write_cortical_depth_separate_geojsons(
            output_dir,
            result,
            stem=f"{ds.lower()}_cortical_depth",
        )
        atlas_note = ", atlas outlines and flagged tissue left out: export the combined file to keep them"
        atlas_note = atlas_note if result.has_atlas_outlines else ""
        self._set_status(
            f"{ds} exported {len(written)} separate cortical-depth GeoJSON file(s) to {Path(output_dir)} "
            f"(warnings={len(result.warnings)}{atlas_note})."
        )
        return result

    def snap_cortical_depth_side_edges(self, dataset_name: str) -> bool:
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return False
        ds = self.active_dataset
        pial_layer = self._find_cortical_depth_annotation_layer(ds, "pia")
        wm_layer = self._find_cortical_depth_annotation_layer(ds, "wm")
        side_layer = self._find_cortical_depth_annotation_layer(ds, "side")
        snapped = snap_cortical_depth_boundaries_to_edge(
            self._annotation_layer_shapes(pial_layer),
            self._annotation_layer_shapes(wm_layer),
            self._annotation_layer_shapes(side_layer),
        )
        if pial_layer is not None:
            pial_layer.data = snapped["pia"]
        if wm_layer is not None:
            wm_layer.data = snapped["wm"]
        try:
            active_layer = pial_layer or wm_layer
            if active_layer is not None:
                self.viewer.layers.selection.active = active_layer
                active_layer.mode = "select"
        except Exception:
            pass
        self._set_status(
            f"{ds} snapped {len(snapped['pia']) + len(snapped['wm'])} pial/WM boundary line(s) to the tissue edge."
        )
        return True

    def _distance_object_layer_name(self, ds: str, object_type: str) -> str:
        return make_layer_name(ds, DISTANCE_OBJECT_LAYER_TYPE, object_type)

    def _find_distance_object_annotation_layers(self, ds: str) -> list:
        ds = str(ds).upper()
        layers = []
        for layer in self.viewer.layers:
            metadata = getattr(layer, "metadata", {}) or {}
            if metadata.get("distance_object_dataset") == ds and metadata.get(
                "distance_object_type"
            ):
                layers.append(layer)
        return layers

    def _find_distance_object_annotation_layer(self, ds: str, object_type: str):
        ds = str(ds).upper()
        object_type = str(object_type).strip()
        for layer in self._find_distance_object_annotation_layers(ds):
            metadata = getattr(layer, "metadata", {}) or {}
            if str(metadata.get("distance_object_type")) == object_type:
                return layer
        return self._get_layer_by_name(
            self._distance_object_layer_name(ds, object_type)
        )

    def _ensure_distance_object_annotation_layer(
        self,
        ds: str,
        object_type: str,
    ):
        ds = str(ds).upper()
        object_type = str(object_type).strip()
        if not object_type:
            raise ValueError("Object set name must not be blank.")
        layer = self._find_distance_object_annotation_layer(ds, object_type)
        if layer is None:
            layer = self.viewer.add_shapes(
                data=[],
                ndim=2,
                shape_type="polygon",
                name=self._distance_object_layer_name(ds, object_type),
                edge_color=DISTANCE_OBJECT_EDGE_COLOR,
                face_color=DISTANCE_OBJECT_FILL_COLOR,
                edge_width=max(1.5, float(self.args.shape_edge_width) * 2.0),
                visible=True,
                # An empty dict/list makes napari infer float64, after which
                # its blank string default fails with "could not convert
                # string to float". Preserve string IDs explicitly.
                features=pd.DataFrame(
                    {OBJECT_ID_PROPERTY: pd.Series([], dtype="object")}
                ),
                feature_defaults={OBJECT_ID_PROPERTY: ""},
            )
        metadata = getattr(layer, "metadata", None)
        if metadata is None:
            metadata = {}
            layer.metadata = metadata
        metadata["distance_object_dataset"] = ds
        metadata["distance_object_type"] = object_type
        metadata["distance_object_role"] = "analysis_object"
        return layer

    def create_distance_object_annotation_layer(
        self,
        dataset_name: str,
        object_type: str,
    ):
        """Create or activate a named polygon layer for distance analysis."""
        reason = self._unsupported_tool_reason(dataset_name, "object_annotations")
        if reason is not None:
            raise RuntimeError(reason)
        if not self._ensure_dataset_is_active(dataset_name):
            raise RuntimeError(f"Could not activate dataset {dataset_name}.")
        layer = self._ensure_distance_object_annotation_layer(
            self.active_dataset,
            object_type,
        )
        try:
            self.viewer.layers.selection.active = layer
            layer.mode = "add_polygon"
        except Exception:
            pass
        self._set_status(
            f"{self.active_dataset} object layer {str(object_type).strip()!r} ready."
        )
        return layer

    def _distance_object_layer_shape_inputs(
        self,
        layer,
    ) -> list[ObjectAnnotationShapeInput]:
        shapes = self._annotation_layer_shapes(layer)
        object_ids: list[str | None] = [None] * len(shapes)
        try:
            features = getattr(layer, "features", None)
            if features is not None and OBJECT_ID_PROPERTY in features:
                values = list(features[OBJECT_ID_PROPERTY])
                for index, value in enumerate(values[: len(shapes)]):
                    object_ids[index] = str(value).strip() or None
        except Exception:
            pass
        return [
            ObjectAnnotationShapeInput(data=shape, object_id=object_ids[index])
            for index, shape in enumerate(shapes)
        ]

    def _collect_distance_object_annotations(
        self,
        ds: str,
    ) -> dict[str, list[ObjectAnnotationShapeInput]]:
        objects: dict[str, list[ObjectAnnotationShapeInput]] = {}
        for layer in self._find_distance_object_annotation_layers(ds):
            metadata = getattr(layer, "metadata", {}) or {}
            object_type = str(metadata.get("distance_object_type") or "").strip()
            if object_type:
                objects.setdefault(object_type, []).extend(
                    self._distance_object_layer_shape_inputs(layer)
                )
        return objects

    def validate_distance_object_annotations(self, dataset_name: str):
        """Validate every named object polygon layer for one dataset."""
        if not self._ensure_dataset_is_active(dataset_name):
            result = build_object_annotation_geojson(
                {}, dataset=str(dataset_name).upper()
            )
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return result
        ds = self.active_dataset
        result = build_object_annotation_geojson(
            self._collect_distance_object_annotations(ds),
            dataset=ds,
        )
        feature_count = len(result.geojson.get("features", []))
        if result.ok:
            self._set_status(
                f"{ds} object annotations valid: features={feature_count}, "
                f"warnings={len(result.warnings)}."
            )
        else:
            self._set_status(
                f"{ds} object annotations invalid: errors={len(result.errors)}."
            )
        return result

    def export_distance_object_annotations(
        self,
        dataset_name: str,
        path: Path,
    ):
        """Validate and write all named object layers to one GeoJSON file."""
        result = self.validate_distance_object_annotations(dataset_name)
        if not result.ok:
            return result
        write_object_annotation_geojson(path, result)
        self._set_status(
            f"{str(dataset_name).upper()} exported "
            f"{len(result.geojson.get('features', []))} object polygons to {path}."
        )
        return result

    def load_distance_object_annotations(
        self,
        dataset_name: str,
        path: Path,
    ) -> int:
        """Load or replace named object layers from an existing GeoJSON file."""
        reason = self._unsupported_tool_reason(dataset_name, "object_annotations")
        if reason is not None:
            raise RuntimeError(reason)
        if not self._ensure_dataset_is_active(dataset_name):
            raise RuntimeError(f"Could not activate dataset {dataset_name}.")
        objects = read_object_annotation_geojson(path)
        loaded = 0
        active_layer = None
        for object_type, shape_inputs in objects.items():
            layer = self._ensure_distance_object_annotation_layer(
                self.active_dataset,
                object_type,
            )
            layer.data = [shape_input.data for shape_input in shape_inputs]
            layer.features = pd.DataFrame(
                {
                    OBJECT_ID_PROPERTY: [
                        shape_input.object_id or "" for shape_input in shape_inputs
                    ]
                }
            )
            loaded += len(shape_inputs)
            active_layer = layer
        try:
            if active_layer is not None:
                self.viewer.layers.selection.active = active_layer
                active_layer.mode = "select"
        except Exception:
            pass
        self._set_status(
            f"{self.active_dataset} loaded {loaded} object polygons from {path}."
        )
        return loaded

    def _ensure_dataset_is_active(self, dataset_name: str) -> bool:
        ds = str(dataset_name).upper()
        if self.active_dataset != ds:
            self.load_dataset(ds, force=False)
        return self.active_dataset == ds and self._active_sdata is not None

    def _ensure_images_loaded(self, ds: str):
        if self._active_images_sdata is not None and len(self._active_images_sdata.images) > 0:
            return
        cfg = self.datasets[ds]
        self._active_images_sdata = sd.read_zarr(str(cfg.zarr_path), selection=("images",))

    def _startup_segmentation_keys(self) -> list[str]:
        """Auto-load available Cellpose, ProSeg and ProSeg hybrid masks.

        Prefer MerXen's exact ``MOSAIK_*`` keys, otherwise resolve aligned or
        variant names while keeping ProSeg and ProSeg hybrid distinct.
        Each mask is skipped when its ``--skip-*`` flag is set. When no MOSAIK
        mask matched, the platform's ``startup_shape_keys`` (Atera's vendor
        ``atera_cell_boundaries``, or its label alias in labels mode) load instead.
        """
        keys = list(self._segmentation_keys)
        selected: list[str] = []
        for token, skip in (
            ("cellpose", bool(getattr(self.args, "skip_cellpose", False))),
            ("proseg", bool(getattr(self.args, "skip_proseg", False))),
            ("proseg_hybrid", bool(getattr(self.args, "skip_proseg_hybrid", False))),
        ):
            if skip:
                continue
            exact = f"MOSAIK_{token}"
            if exact in keys:
                selected.append(exact)
                continue
            match = next((k for k in keys if segmentation_method(k) == token), None)
            if match is not None:
                selected.append(match)
        if not selected:
            # No MOSAIK mask: fall back to the platform's own original cell mask
            # (Atera's vendor cells), by shape key or its label element.
            spec = self._dataset_platform_spec(getattr(self, "active_dataset", None))
            labels_mode = self._segmentation_source() == "labels"
            for shape_key in spec.startup_shape_keys if spec is not None else ():
                candidate = f"{shape_key}_labels" if labels_mode else shape_key
                if candidate in keys:
                    selected.append(candidate)
        return list(dict.fromkeys(selected))

    def _start_startup_autoload(self, ds: str):
        """Kick off the default background loads once dataset metadata is ready.

        Images, Cellpose/ProSeg/ProSeg hybrid masks and transcripts load in their
        own napari thread_worker, so this returns immediately and the UI stays
        responsive while the busy progress bar tracks each stage. Cell-mask value
        overlays are intentionally NOT loaded here (on-demand only).

        Images are requested first so the camera auto-fits to the image extent (the
        tight tissue bounding box) rather than the transcript point cloud. The long
        gene-layer list is still kept at the bottom of the layer list -- not via
        load order, but by explicitly pinning it there once built (see
        :meth:`_move_gene_layers_to_bottom`), so this ordering and the list ordering
        are independent.
        """
        if not bool(getattr(self.args, "skip_images", False)) and self._image_keys:
            self.load_images_on_demand(ds)

        mask_keys = self._startup_segmentation_keys()
        if mask_keys:
            self.load_selected_labels(ds, mask_keys)

        if not bool(getattr(self.args, "skip_transcripts", False)):
            if self._uses_lazy_cell_queries(ds):
                # Atera: the engine loads in the background. Quietly (progress
                # bar only), so the 'metadata loaded' status and any one-shot
                # detection notice it carries stay visible.
                self._open_atera_gene_inspector(ds, reuse_cached=True, announce=False)
            elif self._active_store_has_points():
                self.open_gene_inspector(ds, reuse_cached=True)
            else:
                log.info("[%s] Store has no points element; skipping transcript autoload.", ds)
                # The assignment-source list must not keep the previous dataset's entries.
                self._publish_transcript_sources()
                self._set_status(f"{ds} has no transcripts; images and masks only.")

    def _active_store_has_points(self) -> bool:
        try:
            points = getattr(self._active_sdata, "points", None)
            return points is not None and len(points) > 0
        except Exception:
            return True  # unknown: keep the previous behaviour

    @staticmethod
    def _enumerate_image_channels_for(images_sdata) -> list[tuple[str, str]]:
        entries: list[tuple[str, str]] = []
        if images_sdata is None:
            return entries
        try:
            image_keys = standalone_element_keys(images_sdata.images)
        except Exception:
            return entries
        for image_key in sorted(image_keys):
            try:
                base = ensure_cyx(get_scale0_dataarray(images_sdata.images[image_key]))
                entries.extend((image_key, str(channel)) for channel in channel_labels(base))
            except Exception as exc:
                log.warning("Could not read channels for image '%s' (%s)", image_key, exc)
        return entries

    def _prepare_dataset_session(
        self, ds: str, cfg: DatasetConfig, cancel_token: Event
    ) -> DatasetSession:
        """Read all startup metadata away from the Qt GUI thread."""
        if cancel_token.is_set():
            raise RuntimeError("Dataset load cancelled")
        selection = startup_selection(self._segmentation_source())
        sdata = sd.read_zarr(str(cfg.zarr_path), selection=selection)
        if cancel_token.is_set():
            raise RuntimeError("Dataset load cancelled")
        try:
            images_sdata = sd.read_zarr(str(cfg.zarr_path), selection=("images",))
        except Exception as exc:
            log.warning("[%s] Could not read images element (%s); continuing without images.", ds, exc)
            images_sdata = None
        x_transform, y_transform = self._resolve_dataset_pixel_transform(ds, cfg)
        if self._segmentation_source() == "labels":
            # A vendor raster already shown through its complete MerXen alias
            # (e.g. Atera cell_labels behind atera_cell_boundaries_labels) is
            # listed once, under the alias.
            hidden = hidden_vendor_label_keys(vendor_label_alias_markers(cfg.zarr_path))
            segmentation_keys = sorted(
                key for key in standalone_element_keys(sdata.labels) if key not in hidden
            )
            if not segmentation_keys:
                raise RuntimeError(
                    "No labels found in this store. Generate label layers first or use "
                    "`--segmentation-source shapes`."
                )
        else:
            # The paired view shows MerXen's aligned copies (``*_aligned_nonrigid``);
            # a standalone dataset lists only its native-frame elements.
            segmentation_keys = sorted(standalone_element_keys(sdata.shapes))
        image_keys = sorted(standalone_element_keys(getattr(images_sdata, "images", {})))
        image_channels = self._enumerate_image_channels_for(images_sdata)

        cellpose_channels: list[str] = []
        cellpose_statistics: list[str] = []
        cellpose_available = False
        quantification = discover_mask_quantification(cfg.zarr_path)
        if quantification is not None:
            features = cellpose_quantification_features(cfg.zarr_path, quantification.table_key)
            cellpose_channels = sorted(set(cellpose_quantification_channel_labels(features)))
            order = ["min", "median", "mean", "max", "iqr"]
            cellpose_statistics = sorted(
                {feature.statistic for feature in features},
                key=lambda value: (0, order.index(value)) if value in order else (1, value),
            )
            cellpose_available = True
        cell_type_available = {
            source.key: bool(cell_type_levels(cfg.zarr_path, source.key))
            for source in CELL_TYPE_SOURCES
        }
        return DatasetSession(
            dataset=ds,
            config=cfg,
            sdata=sdata,
            images_sdata=images_sdata,
            x_transform=x_transform,
            y_transform=y_transform,
            segmentation_keys=segmentation_keys,
            image_keys=image_keys,
            image_channels=image_channels,
            cellpose_channels=cellpose_channels,
            cellpose_statistics=cellpose_statistics,
            cellpose_values_available=cellpose_available,
            quantification=quantification,
            cell_type_available=cell_type_available,
            umap_available={source.key: cell_umap_available(cfg.zarr_path, source.key)
                            for source in CELL_TYPE_SOURCES},
        )

    def _session_cache_budget_bytes(self) -> int:
        configured = getattr(self.args, "session_cache_gb", None)
        if configured is not None:
            return max(0, int(float(configured) * (1024**3)))
        if psutil is None:
            return 4 * 1024**3
        return int(min(8 * 1024**3, psutil.virtual_memory().total * 0.20))

    def _evict_dataset_sessions(self) -> None:
        budget = self._session_cache_budget_bytes()
        total = sum(session.estimated_bytes() for session in self._dataset_sessions.values())
        for key in list(self._dataset_sessions.keys()):
            if total <= budget:
                break
            if key == self.active_dataset:
                continue
            session = self._dataset_sessions.pop(key)
            total -= session.estimated_bytes()
            log.info("Evicted prepared %s session from the in-memory LRU cache", key)

    def _apply_dataset_session(
        self,
        generation: int,
        session: DatasetSession,
        mem_before: dict[str, float],
        started_at: float,
    ) -> None:
        if generation != self._dataset_load_generation or self._dataset_load_cancel.is_set():
            return
        self._dataset_load_worker = None
        self._dataset_loading_key = None
        self._cancel_background_tasks()
        self._deactivate_registration()
        # A controller-level standalone activation can occur while a pair is
        # visible (for example through an integration calling load_dataset
        # directly).  Tear down the grid registry only once the replacement
        # session is ready, so a failed metadata read leaves the pair intact.
        if self._paired_session is not None:
            self._deactivate_paired_view()
        self._clear_layers()
        gc.collect()
        ds = session.dataset
        self.active_dataset = ds
        left_panel = getattr(self, "_left_panel_adapter", None)
        if left_panel is not None:
            left_panel.set_rotation_dataset([self.datasets[ds].zarr_path])
        self._active_sdata = session.sdata
        self._active_images_sdata = session.images_sdata
        self._x_transform = session.x_transform
        self._y_transform = session.y_transform
        self._segmentation_keys = list(session.segmentation_keys)
        self._image_keys = list(session.image_keys)
        self._image_channels = list(session.image_channels)
        session.last_used = time.monotonic()
        self._dataset_sessions[ds] = session
        self._dataset_sessions.move_to_end(ds)
        self._publish_shape_keys()
        self._publish_loaded_segmentation_keys()
        self._publish_image_entries()
        self._publish_loaded_image_entries()
        self._publish_cellpose_value_options()
        self._publish_cell_type_options()
        self._publish_umap_options()
        self._publish_spatialdata_explorer()
        self._publish_dataset_capabilities()
        self._publish_cell_groups()
        self._update_scale_bar_visibility()
        self._end_progress("dataset")
        elapsed = time.time() - started_at
        mem_after = memory_snapshot_gb()
        self._set_status(
            self._with_load_notice(
                ds,
                f"{ds} metadata loaded in {elapsed:.1f}s | images={len(self._image_keys)} "
                f"{self._segmentation_layer_type()}_keys={len(self._segmentation_keys)} | "
                f"RSS {mem_before['rss_gb']:.1f}->{mem_after['rss_gb']:.1f} GB | "
                "starting progressive background loads…",
                consume=True,
            )
        )
        self._evict_dataset_sessions()
        self._start_startup_autoload(ds)
        self._schedule_canvas_visibility_repair(ds)

    def _with_load_notice(self, ds: str, text: str, *, consume: bool = False) -> str:
        """Prefix ``text`` with the pending load notice for ``ds``, if any."""
        pending = getattr(self, "_pending_load_notice", None)
        if pending is None or pending[0] != ds:
            return text
        if consume:
            self._pending_load_notice = None
        return f"{pending[1]} {text}"

    def _handle_dataset_load_error(self, generation: int, ds: str, exc) -> None:
        if generation != self._dataset_load_generation:
            return
        self._dataset_load_worker = None
        self._dataset_loading_key = None
        self._end_progress("dataset")
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        if not self._dataset_load_cancel.is_set():
            self._set_status(
                self._with_load_notice(ds, f"Failed to load {ds}: {message}", consume=True)
            )
            log.error("[%s] Failed to load dataset: %s", ds, message)
        self._pending_load_notice = None

    def load_dataset(self, dataset_name: str, force: bool = False):
        ds = str(dataset_name).upper()
        if ds == REGISTRATION_DATASET:
            if self.active_dataset == ds and not force and self._registration_active():
                return True
            cfg = self.datasets.get(ds)
            if cfg is None:
                self._set_status(f"Unknown dataset: {dataset_name}")
                return False
            return self.load_registration_store(cfg.zarr_path) is not False
        if ds not in self.datasets:
            self._set_status(f"Unknown dataset: {dataset_name}")
            return False

        if (self.active_dataset == ds) and (not force):
            return True
        request_key = (ds, bool(force))
        if self._dataset_loading_key == request_key and self._dataset_load_worker is not None:
            self._set_status(f"{ds} metadata load is already running.")
            return True

        # Stop dataset-bound builders as soon as a switch is requested. The old
        # layers stay visible until the new session is ready, but no stale job
        # keeps competing with its metadata reads or writing into its store.
        self._cancel_background_tasks()
        self._reset_progress()
        mem_before = memory_snapshot_gb()
        t0 = time.time()
        cfg = self.datasets[ds]
        if force:
            # A forced reload may follow an in-place table update. Do not reuse
            # per-cell annotations read before that update.
            self._cell_type_states.pop(ds, None)
        self._dataset_load_generation += 1
        generation = self._dataset_load_generation
        self._dataset_load_cancel.set()
        self._dataset_load_cancel = Event()
        cancel_token = self._dataset_load_cancel
        self._dataset_loading_key = request_key
        if force:
            self._dataset_sessions.pop(ds, None)
        cached = self._dataset_sessions.get(ds)
        pending = getattr(self, "_pending_load_notice", None)
        if pending is not None and pending[0] != ds:
            self._pending_load_notice = None
        self._begin_progress("dataset", self._with_load_notice(ds, f"Loading {ds} metadata…"))
        if cached is not None:
            self._apply_dataset_session(generation, cached, mem_before, t0)
            return True

        def compute():
            with self._store_io_slots:
                return self._prepare_dataset_session(ds, cfg, cancel_token)

        if thread_worker is None:
            try:
                session = compute()
            except Exception as exc:
                self._handle_dataset_load_error(generation, ds, exc)
                return False
            self._apply_dataset_session(generation, session, mem_before, t0)
            return True

        worker = thread_worker(compute)()
        worker.returned.connect(
            lambda session, gen=generation, mb=mem_before, start=t0: self._apply_dataset_session(
                gen, session, mb, start
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, d=ds: self._handle_dataset_load_error(gen, d, exc)
        )
        self._dataset_load_worker = worker
        worker.start()
        return True

    def _build_dataset_config(self, platform: str, zarr_path: Path) -> DatasetConfig:
        return dataset_config_for(platform, zarr_path, self.args)

    @staticmethod
    def _paired_image_slots(
        contract: PairedDataContract,
        stores: dict[str, object],
    ) -> tuple[PairedImageSlot, ...]:
        """Pair exact image channels by normalized channel name and occurrence."""
        grouped: dict[tuple[str, int], list[PairedImageSource]] = {}
        labels: dict[tuple[str, int], str] = {}
        order: list[tuple[str, int]] = []
        for platform in ("MERSCOPE", "XENIUM"):
            profile = contract.profile(platform)
            occurrences: dict[str, int] = {}
            for image_key in profile.image_keys:
                image = ensure_cyx(get_scale0_dataarray(stores[platform].images[image_key]))
                for channel in channel_labels(image):
                    token = str(channel).strip().casefold()
                    occurrence = occurrences.get(token, 0)
                    occurrences[token] = occurrence + 1
                    group_key = (token, occurrence)
                    if group_key not in grouped:
                        grouped[group_key] = []
                        labels[group_key] = str(channel)
                        order.append(group_key)
                    grouped[group_key].append(
                        PairedImageSource(platform, str(image_key), str(channel))
                    )
        slots: list[PairedImageSlot] = []
        for token, occurrence in order:
            group_key = (token, occurrence)
            label = labels[group_key]
            key = label if occurrence == 0 else f"{label} ({occurrence + 1})"
            slots.append(
                PairedImageSlot(
                    key=key,
                    label=label,
                    sources=tuple(grouped[group_key]),
                )
            )
        return tuple(slots)

    def _prepare_paired_dataset_session(
        self,
        configs: dict[str, DatasetConfig],
        view_mode: ViewMode,
        cancel_token: Event,
    ) -> PairedDatasetSession:
        """Open both stores lazily and validate the complete MerXen handoff."""
        stores: dict[str, object] = {}
        for platform in ("MERSCOPE", "XENIUM"):
            if cancel_token.is_set():
                raise RuntimeError("Paired dataset load cancelled")
            stores[platform] = sd.read_zarr(str(configs[platform].zarr_path))
        contract = resolve_paired_data_contract(
            stores["MERSCOPE"], stores["XENIUM"]
        )
        self._validate_paired_raster_grid(contract, stores)
        segmentation_keys = tuple(
            dict.fromkeys(
                segmentation.logical_key
                for platform in ("MERSCOPE", "XENIUM")
                for segmentation in contract.profile(platform).segmentations
            )
        )
        return PairedDatasetSession(
            configs=configs,
            sdata=stores,
            contract=contract,
            view_mode=view_mode,
            image_slots=self._paired_image_slots(contract, stores),
            segmentation_keys=segmentation_keys,
        )

    def _validate_paired_raster_grid(
        self,
        contract: PairedDataContract,
        stores: dict[str, object],
    ) -> None:
        """Reject paired rasters that do not occupy the declared fixed grid."""
        expected = (int(contract.fixed_height), int(contract.fixed_width))
        mismatches: list[str] = []
        for platform in ("MERSCOPE", "XENIUM"):
            profile = contract.profile(platform)
            store = stores[platform]
            for image_key in profile.image_keys:
                levels = [
                    (str(name), ensure_cyx(level))
                    for name, level in image_scale_dataarrays(
                        store.images[image_key]
                    )
                ]
                if len(levels) == 1:
                    pyramid_key = profile.image_pyramid_keys.get(image_key)
                    if pyramid_key and pyramid_key in store.images:
                        levels.extend(
                            (f"pyramid:{name}", ensure_cyx(level))
                            for name, level in image_scale_dataarrays(
                                store.images[pyramid_key]
                            )
                        )
                if not levels:
                    mismatches.append(
                        f"{platform} images/{image_key} has no 2D scale"
                    )
                    continue
                image = levels[0][1]
                actual = tuple(int(value) for value in image.shape[-2:])
                if actual != expected:
                    mismatches.append(
                        f"{platform} images/{image_key} is {actual}"
                    )
                expected_channels = channel_labels(image)
                previous_shape = actual
                for level_name, level in levels[1:]:
                    level_channels = channel_labels(level)
                    shape = tuple(int(value) for value in level.shape[-2:])
                    if level_channels != expected_channels:
                        mismatches.append(
                            f"{platform} images/{image_key} changes channels "
                            f"at {level_name}"
                        )
                    if not (
                        all(
                            current <= previous
                            for current, previous in zip(shape, previous_shape)
                        )
                        and any(
                            current < previous
                            for current, previous in zip(shape, previous_shape)
                        )
                    ):
                        mismatches.append(
                            f"{platform} images/{image_key} is not coarser "
                            f"at {level_name}: {previous_shape} -> {shape}"
                        )
                    previous_shape = shape
            for segmentation in profile.segmentations:
                for collection_key, pyramid_key in (
                    (
                        segmentation.label_key,
                        segmentation.label_pyramid_key,
                    ),
                    (segmentation.outline_key, None),
                ):
                    if not collection_key or collection_key not in store.labels:
                        continue
                    levels = self._raster_scale_levels(
                        store.labels[collection_key]
                    )
                    if (
                        len(levels) == 1
                        and pyramid_key
                        and pyramid_key in store.labels
                    ):
                        levels.extend(
                            (f"pyramid:{name}", data)
                            for name, data in self._raster_scale_levels(
                                store.labels[pyramid_key]
                            )
                        )
                    if not levels:
                        mismatches.append(
                            f"{platform} labels/{collection_key} has no 2D scale"
                        )
                        continue
                    actual = tuple(
                        int(value) for value in levels[0][1].shape[-2:]
                    )
                    if actual != expected:
                        mismatches.append(
                            f"{platform} labels/{collection_key} is {actual}"
                        )
                    previous_shape = actual
                    for level_name, level in levels[1:]:
                        shape = tuple(
                            int(value) for value in level.shape[-2:]
                        )
                        if not (
                            all(
                                current <= previous
                                for current, previous in zip(
                                    shape, previous_shape
                                )
                            )
                            and any(
                                current < previous
                                for current, previous in zip(
                                    shape, previous_shape
                                )
                            )
                        ):
                            mismatches.append(
                                f"{platform} labels/{collection_key} is not "
                                f"coarser at {level_name}: "
                                f"{previous_shape} -> {shape}"
                            )
                        previous_shape = shape
        if mismatches:
            raise PairedDataContractError(
                "Materialized paired rasters do not match the MerXen fixed "
                f"grid {expected}: " + "; ".join(mismatches)
            )

    @staticmethod
    def _paired_napari_affine(contract: PairedDataContract) -> np.ndarray:
        """Convert the manifest's x/y affine into Napari's y/x convention."""
        matrix = np.asarray(contract.merscope.pixel_to_world_affine, dtype=float)
        return np.asarray(
            [
                [matrix[1, 1], matrix[1, 0], matrix[1, 2]],
                [matrix[0, 1], matrix[0, 0], matrix[0, 2]],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @staticmethod
    def _paired_placeholder_layer(identity: LayerIdentity):
        """Return an uninserted, invisible layer that preserves grid stride."""
        return napari.layers.Points(
            np.empty((0, 2), dtype=np.float32),
            name=f"{identity.platform} placeholder",
            size=0.1,
            opacity=0.0,
            visible=False,
        )

    def _paired_image_levels(
        self,
        platform: str,
        image_key: str,
    ) -> list[tuple[str, object]]:
        """Read a base image plus its already-materialized pyramid, without writes."""
        session = self._paired_session
        if session is None:
            return []
        store = session.sdata[platform]
        profile = session.contract.profile(platform)
        base = [
            (str(name), ensure_cyx(level))
            for name, level in image_scale_dataarrays(store.images[image_key])
        ]
        levels = list(base)
        if len(base) == 1:
            pyramid_key = profile.image_pyramid_keys.get(image_key)
            if pyramid_key and pyramid_key in store.images:
                levels.extend(
                    (f"pyramid:{name}", ensure_cyx(level))
                    for name, level in image_scale_dataarrays(
                        store.images[pyramid_key]
                    )
                )
        if not levels:
            return []
        expected_channels = channel_labels(levels[0][1])
        previous_shape = tuple(int(value) for value in levels[0][1].shape[-2:])
        for level_name, level in levels[1:]:
            actual_channels = channel_labels(level)
            if actual_channels != expected_channels:
                raise PairedDataContractError(
                    f"{platform} image pyramid for {image_key!r} changes "
                    f"channels at {level_name!r}."
                )
            shape = tuple(int(value) for value in level.shape[-2:])
            if not (
                all(current <= previous for current, previous in zip(shape, previous_shape))
                and any(current < previous for current, previous in zip(shape, previous_shape))
            ):
                raise PairedDataContractError(
                    f"{platform} image pyramid for {image_key!r} is not "
                    f"strictly coarser at {level_name!r}: {previous_shape} -> {shape}."
                )
            previous_shape = shape
        return levels

    def _paired_label_levels(
        self,
        platform: str,
        segmentation: SegmentationProfile,
        *,
        outline: bool,
    ) -> tuple[list[object], str]:
        """Return precomputed label/outline levels for one contract segmentation."""
        session = self._paired_session
        if session is None:
            return [], ""
        labels = session.sdata[platform].labels
        if outline:
            key = segmentation.outline_key
            if not key or key not in labels:
                return [], ""
            levels = [
                data for _name, data in self._raster_scale_levels(labels[key])
            ]
            self._validate_paired_label_level_shapes(platform, key, levels)
            return levels, key
        key = segmentation.label_key
        if not key or key not in labels:
            return [], ""
        levels = [data for _name, data in self._raster_scale_levels(labels[key])]
        if len(levels) == 1:
            pyramid_key = segmentation.label_pyramid_key
            if pyramid_key and pyramid_key in labels:
                levels.extend(
                    data
                    for _name, data in self._raster_scale_levels(labels[pyramid_key])
                )
        self._validate_paired_label_level_shapes(platform, key, levels)
        return levels, key

    @staticmethod
    def _validate_paired_label_level_shapes(
        platform: str,
        label_key: str,
        levels: list[object],
    ) -> None:
        if not levels:
            return
        previous_shape = tuple(int(value) for value in levels[0].shape[-2:])
        for index, level in enumerate(levels[1:], start=1):
            shape = tuple(int(value) for value in level.shape[-2:])
            if not (
                all(current <= previous for current, previous in zip(shape, previous_shape))
                and any(current < previous for current, previous in zip(shape, previous_shape))
            ):
                raise PairedDataContractError(
                    f"{platform} label pyramid for {label_key!r} is not "
                    f"strictly coarser at level {index}: {previous_shape} -> {shape}."
                )
            previous_shape = shape

    def _remove_paired_anchor(self) -> None:
        registry = self._paired_registry
        if registry is not None:
            registry.remove_slot(LayerSlotKey("reference", "layout-anchor"))

    def _remove_paired_slot(self, key: LayerSlotKey) -> tuple[object, ...]:
        """Remove a logical pair while retaining a valid empty-view anchor."""
        registry = self._paired_registry
        if registry is None or key not in registry.slot_keys:
            return ()
        anchor = LayerSlotKey("reference", "layout-anchor")
        if registry.slot_count == 1 and key != anchor:
            registry.ensure_slot(anchor, side_visible=False)
        return registry.remove_slot(key)

    def _load_paired_image_slots(self, slot_keys=None) -> int:
        session = self._paired_session
        registry = self._paired_registry
        if session is None or registry is None:
            return 0
        wanted = None if slot_keys is None else {str(key) for key in slot_keys}
        added = 0
        affine = self._paired_napari_affine(session.contract)
        for slot in session.image_slots:
            if wanted is not None and slot.key not in wanted:
                continue
            for source in slot.sources:
                identity = LayerIdentity(source.platform, "image", channel=slot.key)
                if registry.layer_for(identity) is not None:
                    continue
                levels = self._paired_image_levels(source.platform, source.image_key)
                if not levels:
                    continue
                base = levels[0][1]
                labels = channel_labels(base)
                try:
                    channel_index = labels.index(source.channel)
                except ValueError:
                    continue
                channel_levels = [
                    image.isel(c=channel_index).data for _name, image in levels
                ]
                data = channel_levels if len(channel_levels) > 1 else channel_levels[0]
                visible = (
                    not self.args.hide_images
                    and source.channel in self._default_visible_channels(labels)
                )
                kwargs = {
                    "name": slot.key,
                    "affine": affine,
                    "colormap": image_colormap_for_channel(
                        source.channel, channel_index
                    ),
                    "blending": "additive",
                    "cache": NAPARI_DASK_CACHE_ENABLED,
                    "opacity": self.args.image_opacity,
                    "visible": visible,
                    "multiscale": len(channel_levels) > 1,
                    "metadata": {
                        "spatialdata_element_key": source.image_key,
                        "spatialdata_channel": source.channel,
                    },
                }
                limits = contrast_limits_from_dtype(channel_levels[0])
                if limits is not None:
                    kwargs["contrast_limits"] = limits
                layer = napari.layers.Image(data, **kwargs)
                registry.register_layer(identity, layer)
                added += 1
            session.loaded_image_slots.add(slot.key)
        if added:
            self._remove_paired_anchor()
        self._publish_loaded_image_entries()
        return added

    def _paired_segmentation_profile(
        self, platform: str, logical_key: str
    ) -> SegmentationProfile | None:
        session = self._paired_session
        if session is None:
            return None
        return session.contract.profile(platform).segmentation(logical_key)

    def _load_paired_segmentations(self, logical_keys) -> int:
        session = self._paired_session
        registry = self._paired_registry
        if session is None or registry is None:
            return 0
        added = 0
        affine = self._paired_napari_affine(session.contract)
        missing: list[str] = []
        for logical_key in dict.fromkeys(str(key) for key in logical_keys):
            for platform in ("MERSCOPE", "XENIUM"):
                identity = LayerIdentity(platform, "segmentation", logical_key)
                if registry.layer_for(identity) is not None:
                    continue
                segmentation = self._paired_segmentation_profile(
                    platform, logical_key
                )
                if segmentation is None:
                    continue
                levels, outline_key = self._paired_label_levels(
                    platform, segmentation, outline=True
                )
                if levels:
                    color = np.asarray(
                        segmentation_color(logical_key),
                        dtype=np.float32,
                    )
                    layer = napari.layers.Image(
                        levels if len(levels) > 1 else levels[0],
                        name=logical_key,
                        affine=affine,
                        colormap=outline_coverage_colormap(
                            f"{platform}_{logical_key}_outline",
                            color,
                            alpha=float(self.args.shape_opacity),
                        ),
                        contrast_limits=(0.0, float(OUTLINE_COVERAGE_MAX)),
                        cache=NAPARI_DASK_CACHE_ENABLED,
                        interpolation2d=str(
                            getattr(
                                self.args,
                                "label_interpolation",
                                "nearest",
                            )
                        ),
                        multiscale=len(levels) > 1,
                        opacity=self.args.shape_opacity,
                        blending="additive",
                        visible=not self.args.hide_shapes,
                        metadata={
                            "spatialdata_shape_key": segmentation.shape_key,
                            "spatialdata_label_key": segmentation.label_key,
                            "spatialdata_outline_key": outline_key,
                            "logical_segmentation": logical_key,
                        },
                    )
                else:
                    # MerXen normally pre-materialises coverage outlines, but a
                    # complete aligned label pyramid is also a valid read-only
                    # display source.  Falling back to a Labels contour keeps
                    # paired loading cheap without rasterising shapes or writing
                    # viewer caches into either store.
                    levels, label_key = self._paired_label_levels(
                        platform, segmentation, outline=False
                    )
                    if not levels:
                        missing.append(
                            f"{platform} {logical_key} materialized labels"
                        )
                        continue
                    layer = napari.layers.Labels(
                        levels if len(levels) > 1 else levels[0],
                        name=logical_key,
                        affine=affine,
                        cache=NAPARI_DASK_CACHE_ENABLED,
                        multiscale=len(levels) > 1,
                        opacity=self.args.shape_opacity,
                        blending="translucent",
                        visible=not self.args.hide_shapes,
                        metadata={
                            "spatialdata_shape_key": segmentation.shape_key,
                            "spatialdata_label_key": label_key,
                            "logical_segmentation": logical_key,
                        },
                    )
                    layer.colormap = DirectLabelColormap(color_dict={
                        0: (0.0, 0.0, 0.0, 0.0), None: segmentation_color(logical_key),
                    })
                    try:
                        layer.contour = max(
                            1,
                            int(
                                getattr(
                                    self.args,
                                    "label_contour_width",
                                    1,
                                )
                            ),
                        )
                    except Exception:
                        log.debug(
                            "Napari Labels contour styling is unavailable for %s",
                            layer.name,
                            exc_info=True,
                        )
                registry.register_layer(identity, layer)
                try:
                    layer.events.visible.connect(
                        self._on_segmentation_visibility_changed
                    )
                except Exception:
                    pass
                added += 1
            if any(
                registry.layer_for(LayerIdentity(platform, "segmentation", logical_key))
                is not None
                for platform in ("MERSCOPE", "XENIUM")
            ):
                session.loaded_segmentations.add(logical_key)
        if added:
            self._remove_paired_anchor()
        if missing:
            log.warning(
                "Paired view skipped missing materialized layers: %s",
                ", ".join(missing),
            )
        self._publish_loaded_segmentation_keys()
        return added

    def _paired_startup_segmentation_keys(self) -> list[str]:
        session = self._paired_session
        if session is None:
            return []
        selected: list[str] = []
        for token, skip in (
            ("cellpose", bool(getattr(self.args, "skip_cellpose", False))),
            ("proseg", bool(getattr(self.args, "skip_proseg", False))),
            ("proseg_hybrid", bool(getattr(self.args, "skip_proseg_hybrid", False))),
        ):
            if skip:
                continue
            match = next(
                (key for key in session.segmentation_keys if segmentation_method(key) == token),
                None,
            )
            if match is not None:
                selected.append(match)
        return list(dict.fromkeys(selected))

    def _apply_paired_dataset_session(
        self,
        generation: int,
        session: PairedDatasetSession,
        started_at: float,
    ) -> None:
        if generation != self._dataset_load_generation or self._dataset_load_cancel.is_set():
            return
        self._dataset_load_worker = None
        self._dataset_loading_key = None
        self._cancel_background_tasks()
        self._deactivate_registration()
        if self._paired_registry is not None:
            self._paired_registry.grid.enabled = False
        self._paired_registry = None
        self._paired_session = None
        self._clear_layers()
        self.datasets = dict(session.configs)
        self._dataset_sessions.clear()
        self._cell_type_states.clear()
        self.active_dataset = "PAIRED"
        self._active_sdata = session.sdata["MERSCOPE"]
        self._active_images_sdata = session.sdata["MERSCOPE"]
        self._paired_session = session
        self._paired_selected_cells = {"MERSCOPE": [], "XENIUM": []}
        left_panel = getattr(self, "_left_panel_adapter", None)
        if left_panel is not None:
            left_panel.set_rotation_dataset([
                session.configs[platform].zarr_path for platform in ("MERSCOPE", "XENIUM")
            ])
            left_panel.set_paired_mode(True)
        self._paired_registry = PairedLayerRegistry(
            self.viewer,
            self._paired_placeholder_layer,
            strict_layers=True,
            spacing=4.0,
        )
        self._segmentation_keys = list(session.segmentation_keys)
        self._image_keys = [slot.key for slot in session.image_slots]
        self._image_channels = [(slot.key, slot.label) for slot in session.image_slots]
        if self._datasets_changed_callback is not None:
            self._datasets_changed_callback(["PAIRED"], "PAIRED")
        if self._paired_view_mode_callback is not None:
            self._paired_view_mode_callback(session.view_mode)
        self._publish_shape_keys()
        self._publish_image_entries()
        # A new pair starts with no loaded image slots.  Publish that empty
        # state even when --skip-images prevents the loader below from doing so,
        # otherwise overlapping rows can retain the prior session's green state.
        self._publish_loaded_image_entries()
        self._publish_cellpose_value_options()
        self._publish_cell_type_options()
        self._publish_umap_options()
        self._publish_spatialdata_explorer()
        self._publish_cell_groups()
        if not bool(getattr(self.args, "skip_images", False)):
            self._load_paired_image_slots()
        self._load_paired_segmentations(self._paired_startup_segmentation_keys())
        if self._paired_registry.slot_count == 0:
            self._paired_registry.ensure_slot(
                LayerSlotKey("reference", "layout-anchor"), side_visible=False
            )
        self._paired_registry.set_mode(session.view_mode)
        self._update_scale_bar_visibility()
        self._end_progress("dataset")
        self._set_status(
            f"Paired dataset {session.contract.pair_id} loaded in "
            f"{time.time() - started_at:.1f}s ({session.view_mode.value}); "
            "using materialized aligned MERSCOPE images, masks, and transcripts."
        )
        if self._paired_dataset_loaded_callback is not None:
            try:
                self._paired_dataset_loaded_callback(
                    session.configs["MERSCOPE"].zarr_path,
                    session.configs["XENIUM"].zarr_path,
                    session.view_mode,
                )
            except Exception:
                log.exception("Failed to publish successful paired dataset load")
        try:
            self.viewer.reset_view()
        except Exception:
            pass
        if not bool(getattr(self.args, "skip_transcripts", False)):
            self.open_gene_inspector("PAIRED", reuse_cached=False)
        self._schedule_canvas_visibility_repair("PAIRED")

    def _handle_paired_dataset_load_error(
        self, generation: int, exc
    ) -> None:
        if generation != self._dataset_load_generation:
            return
        self._dataset_load_worker = None
        self._dataset_loading_key = None
        self._end_progress("dataset")
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        if not self._dataset_load_cancel.is_set():
            self._set_status(f"Could not open paired dataset: {message}")
            log.error("Could not open paired dataset: %s", message)

    def switch_paired_view(self, view_mode: ViewMode | str):
        """Switch an already-loaded pair without reloading or replacing layers."""
        if self._paired_session is None or self._paired_registry is None:
            self._set_status("Load a paired dataset before switching paired views.")
            return False
        mode = ViewMode.coerce(view_mode)
        self._paired_registry.set_mode(mode)
        self._paired_session.view_mode = mode
        if self._paired_view_mode_callback is not None:
            self._paired_view_mode_callback(mode)
        self._set_status(
            f"Paired dataset switched to {mode.value}; camera navigation remains linked."
        )
        self._force_canvas_redraw()
        return True

    def _deactivate_paired_view(self) -> None:
        if self._paired_registry is not None:
            self._paired_registry.grid.enabled = False
        self._paired_registry = None
        self._paired_session = None
        left_panel = getattr(self, "_left_panel_adapter", None)
        if left_panel is not None:
            left_panel.set_paired_mode(False)
        if self._paired_view_mode_callback is not None:
            self._paired_view_mode_callback(None)

    def _replace_datasets(self, datasets: dict[str, DatasetConfig], initial: str):
        """Swap in a freshly browsed set of datasets and load the initial one."""
        self._dataset_load_cancel.set()
        self._dataset_loading_key = None
        self._cancel_background_tasks()
        self._deactivate_registration()
        self._deactivate_paired_view()
        self._clear_layers()
        self.active_dataset = None
        self._active_sdata = None
        self._active_images_sdata = None
        self._publish_spatialdata_explorer()
        self._dataset_sessions.clear()
        # MERSCOPE/XENIUM are presentation names, not store identities. Keeping
        # these states would join the newly opened masks to the previous store's
        # prefetched cell ids (usually visible first for default ProSeg).
        self._cell_type_states.clear()
        self._update_scale_bar_visibility()
        self.datasets = datasets
        if self._datasets_changed_callback is not None:
            self._datasets_changed_callback(list(datasets.keys()), initial)
        return self.load_dataset(initial, force=True)

    def load_paired_dataset(
        self,
        merscope_path,
        xenium_path,
        view_mode: ViewMode | str = ViewMode.SIDE_BY_SIDE,
    ):
        """Open and atomically validate a simultaneous MERSCOPE/Xenium pair."""
        try:
            mode = ViewMode.coerce(view_mode)
            merscope_path = Path(merscope_path)
            xenium_path = Path(xenium_path)
            for label, path in (("MERSCOPE", merscope_path), ("Xenium", xenium_path)):
                if not path.exists():
                    raise FileNotFoundError(f"{label} zarr path not found: {path}")
                validate_spatialdata_store_compatibility(path)
                # Refuse an authoritatively non-matching store before anything
                # pending is cancelled: a refused request is a no-op.
                refusal = self._paired_slot_refusal(label.upper(), path)
                if refusal is not None:
                    self._set_status(refusal)
                    log.warning("Refused paired load: %s", refusal)
                    return False
            datasets = {
                "MERSCOPE": self._build_dataset_config("MERSCOPE", merscope_path),
                "XENIUM": self._build_dataset_config("XENIUM", xenium_path),
            }
        except Exception as exc:
            self._set_status(f"Could not open paired dataset: {exc}")
            log.exception("Failed to open paired dataset")
            return False
        if not self._confirm_leave_registration():
            self._set_status("Kept the current registration session (unsaved changes).")
            return False
        self._cancel_background_tasks()
        self._reset_progress()
        self._dataset_load_generation += 1
        generation = self._dataset_load_generation
        self._dataset_load_cancel.set()
        self._dataset_load_cancel = Event()
        cancel_token = self._dataset_load_cancel
        self._dataset_loading_key = ("PAIRED", mode.value)
        started_at = time.time()
        self._begin_progress(
            "dataset", f"Validating paired dataset for {mode.value} viewing…"
        )

        def compute():
            with self._store_io_slots:
                return self._prepare_paired_dataset_session(
                    datasets, mode, cancel_token
                )

        if thread_worker is None:
            try:
                session = compute()
            except Exception as exc:
                self._handle_paired_dataset_load_error(generation, exc)
                return False
            self._apply_paired_dataset_session(generation, session, started_at)
            return None

        worker = thread_worker(compute)()
        worker.returned.connect(
            lambda session, gen=generation, start=started_at: self._apply_paired_dataset_session(
                gen, session, start
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation: self._handle_paired_dataset_load_error(
                gen, exc
            )
        )
        self._dataset_load_worker = worker
        worker.start()
        return None

    def load_standalone_dataset(self, platform: str, path):
        """Open a single store browsed from the loader tab (MERSCOPE, Xenium or Atera).

        Order: validate, then the manual-registration redirect, then platform
        detection. Only authoritative detection (``merxen_schema.platform`` or
        ``merxen_native_latest.json``) re-labels a store; heuristics never
        override the requested platform. The effective platform is recorded on
        :attr:`last_standalone_platform`. Returns the ``_replace_datasets``
        result, ``None`` for a registration redirect, or ``False`` when refused.
        """
        platform = str(platform).upper()
        try:
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"{platform} zarr path not found: {path}")
            validate_spatialdata_store_compatibility(path)
        except Exception as exc:
            self._set_status(f"Could not open {platform} dataset: {exc}")
            log.exception("Failed to open standalone %s dataset", platform)
            return False
        try:
            root_attrs = read_root_attrs(path)
        except Exception:
            root_attrs = {}
        if isinstance(root_attrs, dict) and STORE_ATTR in root_attrs:
            self._set_status(
                f"{path.name} is a manual-registration store; "
                "opening it in the Manual registration tab."
            )
            return self.load_registration_store(path)
        detected_message = None
        try:
            detection = detect_store_platform(path)
        except Exception as exc:  # detection is advisory; never block a load on it
            log.warning("Could not detect the platform of %s (%s)", path, exc)
            detection = None
        if (
            detection is not None
            and detection.authoritative
            and detection.platform is not None
            and detection.platform != platform
        ):
            log.warning(
                "Store %s was requested as %s but its metadata says %s (%s); opening it as %s.",
                path,
                platform,
                detection.platform,
                "; ".join(detection.evidence),
                detection.platform,
            )
            platform = detection.platform
            detected_message = (
                f"Detected {platform_display_name(platform)} store; opening as {platform}."
            )
        if platform not in standalone_platforms():
            self._set_status(
                f"Could not open {platform} dataset: standalone viewing supports "
                + ", ".join(platform_display_name(name) for name in standalone_platforms())
                + "."
            )
            return False
        if not self._confirm_leave_registration():
            self._set_status("Kept the current registration session (unsaved changes).")
            return False
        if detected_message is not None:
            self._set_status(detected_message)
        # Carried into the load's progress and final status (see load_dataset),
        # which would otherwise overwrite the notice immediately.
        self._pending_load_notice = (
            (platform, detected_message) if detected_message is not None else None
        )
        datasets = {platform: self._build_dataset_config(platform, path)}
        self.last_standalone_platform = platform
        return self._replace_datasets(datasets, initial=platform)

    def _paired_slot_refusal(self, slot_platform: str, path: Path) -> str | None:
        """Status text refusing ``path`` in the ``slot_platform`` paired slot, or ``None``.

        Only authoritative detection refuses: an Atera store (standalone only)
        or a store of the other paired role. Heuristic or no evidence passes;
        the paired data contract stays the backstop.
        """
        try:
            detection = detect_store_platform(path)
        except Exception as exc:
            log.warning("Could not detect the platform of %s (%s)", path, exc)
            return None
        if not detection.authoritative or detection.platform is None:
            return None
        if detection.platform == slot_platform:
            return None
        if detection.platform not in PAIRED_PLATFORMS:
            return (
                f"{platform_display_name(detection.platform)} stores open standalone only; "
                "paired viewing supports MERSCOPE + Xenium "
                f"({path.name} was given as the {platform_display_name(slot_platform)} store)."
            )
        return (
            f"{path.name} is a {platform_display_name(detection.platform)} store but was given "
            f"as the {platform_display_name(slot_platform)} store of the pair."
        )

    # -- Manual registration host --------------------------------------------------------------
    def load_registration_store(self, path):
        """Open a MerXen manual-registration store (prepared or result) in the registration tab.

        Returns ``None`` when the load started (the loaded callback fires on success) and
        ``False`` when it was refused or failed before starting. Never ``True``.
        """
        try:
            path = Path(path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Manual registration store not found: {path}")
            validate_spatialdata_store_compatibility(path)
            # Refuse anything that is not a registration store before the confirmation and
            # before any pending load or builder is cancelled: a refused request is a no-op.
            read_store_descriptor(path)
        except Exception as exc:
            self._set_status(f"Could not open manual registration store: {exc}")
            log.warning("Could not open manual registration store %s: %s", path, exc)
            return False
        if not self._confirm_leave_registration():
            self._set_status("Kept the current registration session (unsaved changes).")
            return False
        # A newer request supersedes a pending standalone/paired load.
        self._dataset_load_generation += 1
        self._dataset_load_cancel.set()
        self._dataset_load_cancel = Event()
        self._dataset_load_worker = None
        self._dataset_loading_key = None
        self._cancel_background_tasks()
        self._reset_progress()
        started = self._registration.load_store(path)
        return None if started else False

    def set_status(self, text: str) -> None:
        self._set_status(str(text))

    def begin_progress(self, key: str, text: str) -> None:
        self._registration_progress_keys.add(str(key))
        self._begin_progress(str(key), str(text))

    def end_progress(self, key: str) -> None:
        self._registration_progress_keys.discard(str(key))
        self._end_progress(str(key))

    def run_worker(self, compute, on_done, on_error, *, key: str) -> None:
        """Run ``compute`` on a thread worker under the store-IO semaphore.

        Callbacks run on the GUI thread; a superseded or cancelled task never calls back; the
        task runs synchronously when ``thread_worker`` is unavailable.
        """
        key = str(key)
        previous = self._registration_worker_tokens.get(key)
        if previous is not None:
            previous.set()  # supersede the same-key task
        token = Event()
        self._registration_worker_tokens[key] = token

        def guarded():
            with self._store_io_slots:
                if token.is_set():
                    raise _RegistrationTaskCancelled(f"{key} cancelled")
                return compute()

        def current() -> bool:
            return (not token.is_set()) and self._registration_worker_tokens.get(key) is token

        def finish():
            if self._registration_worker_tokens.get(key) is token:
                self._registration_worker_tokens.pop(key, None)
                self._registration_workers.pop(key, None)

        def done(result):
            if not current():
                return
            finish()
            on_done(result)

        def failed(exc):
            if not current():
                return
            finish()
            if isinstance(exc, tuple) and len(exc) > 1:  # napari may deliver (type, value, tb)
                exc = exc[1]
            on_error(exc if isinstance(exc, BaseException) else RuntimeError(str(exc)))

        if thread_worker is None:
            try:
                result = guarded()
            except BaseException as exc:  # noqa: BLE001 - reported through on_error
                failed(exc)
                return
            done(result)
            return
        worker = thread_worker(guarded)()
        worker.returned.connect(done)
        worker.errored.connect(failed)
        self._registration_workers[key] = worker
        worker.start()

    def _cancel_registration_workers(self) -> None:
        # A started save is never cancelled: it must report its result so the registration
        # controller can clear its save state (it ignores a stale callback itself).
        tokens = getattr(self, "_registration_worker_tokens", {})
        workers = getattr(self, "_registration_workers", {})
        for key in [k for k in tokens if k not in _UNCANCELLED_REGISTRATION_KEYS]:
            tokens.pop(key).set()
        for key in [k for k in workers if k not in _UNCANCELLED_REGISTRATION_KEYS]:
            worker = workers.pop(key)
            try:
                worker.quit()
            except Exception:
                pass

    @staticmethod
    def _registration_staging_key(store_path: Path) -> str:
        digest = hashlib.sha1(
            str(Path(store_path).expanduser().absolute()).encode("utf-8")
        ).hexdigest()
        return f"{REGISTRATION_DATASET}@{digest[:12].upper()}"  # upper-case: callers .upper() ds

    def _dataset_store_path(self, dataset_name: str) -> Path:
        key = str(dataset_name).upper()
        cfg = getattr(self, "datasets", {}).get(key)
        if cfg is not None:
            return Path(cfg.zarr_path)
        staged = getattr(self, "_registration_store_paths", {}).get(key)
        if staged is not None:
            return staged
        raise KeyError(key)

    def display_levels(self, image_key: str, sdata, *, cancel_check=None) -> list[object]:
        """(c, y, x) DataArrays, level 0 first: stored pyramid, or s0 + the ds cache (built if missing)."""
        store_path = getattr(sdata, "path", None)
        if store_path is None:
            raise RuntimeError(
                f"Cannot read display levels for images/{image_key}: "
                "the SpatialData object has no store path."
            )
        store_path = Path(store_path)
        staging = self._registration_staging_key(store_path)
        self._registration_store_paths[staging] = store_path
        elem = sdata.images[image_key]
        # The cache build writes into the store, so it runs under MerXen's write lock; a stored
        # pyramid or a cache that is reused as it is needs no lock and never writes.
        needs_build = len(image_scale_dataarrays(elem)) == 1 and not (
            self._image_pyramid_cache_reusable(image_key, sdata, dataset_name=staging)
        )
        build_cache = True
        with ExitStack() as stack:
            if needs_build:
                try:
                    stack.enter_context(
                        store_write_lock(store_path, timeout_s=REGISTRATION_CACHE_LOCK_TIMEOUT_S)
                    )
                except StoreBusyError:
                    log.warning(
                        "Registration store is busy; images/%s uses a runtime overview pyramid.",
                        image_key,
                    )
                    self._set_status(
                        "The registration store is busy; "
                        "showing images without the cached overview pyramid."
                    )
                    build_cache = False
                except OSError as exc:  # the lock file cannot be opened: a read-only location
                    log.warning(
                        "Registration store is not writable (%s); images/%s uses a runtime "
                        "overview pyramid.",
                        exc,
                        image_key,
                    )
                    self._set_status(
                        "The registration store is not writable; "
                        "showing images without the cached overview pyramid."
                    )
                    build_cache = False
            levels, source = self._display_scale_levels_for_image(
                image_key,
                sdata,
                build_cache=build_cache,
                dataset_name=staging,
                target_sdata=sdata,
                cancel_check=cancel_check,
            )
        if cancel_check is not None and bool(cancel_check()):
            raise RuntimeError("Background task cancelled")
        if source == "single":
            levels = complete_image_pyramid_for_display(levels)  # always multiscale for > 1024 px
        return [ensure_cyx(cyx) for _name, cyx in levels]

    def enter_registration_session(self, path, sdata) -> None:
        """Tear down the other views and install the registration dataset (GUI thread)."""
        path = Path(path)
        # 1. Supersede any pending standalone/paired load and stop dataset-bound builders.
        self._dataset_load_generation += 1
        self._dataset_load_cancel.set()
        self._dataset_load_cancel = Event()
        self._dataset_load_worker = None
        self._dataset_loading_key = None
        # Not _cancel_background_tasks: it would cancel the registration load being applied.
        self._cancel_dataset_background_tasks()
        if self._umap_lasso_armed:
            self.set_umap_lasso_active(False)
        # 2. Tear down the previous view.
        if self._paired_session is not None:
            self._deactivate_paired_view()
        self._clear_layers()
        gc.collect()
        # 3. Install the registration dataset.
        self.datasets = {REGISTRATION_DATASET: DatasetConfig(name=REGISTRATION_DATASET, zarr_path=path)}
        self._dataset_sessions.clear()
        self._cell_type_states.clear()
        self.active_dataset = REGISTRATION_DATASET
        self._active_sdata = sdata
        self._active_images_sdata = sdata
        self._x_transform = None
        self._y_transform = None
        self._segmentation_keys = []
        self._image_keys = []
        self._image_channels = []
        grid = getattr(self.viewer, "grid", None)
        if grid is not None:
            grid.enabled = False
        left = getattr(self, "_left_panel_adapter", None)
        if left is not None:
            left.set_registration_mode(True)
        if self._datasets_changed_callback is not None:
            self._datasets_changed_callback([REGISTRATION_DATASET], REGISTRATION_DATASET)
        self._publish_shape_keys()
        self._publish_loaded_segmentation_keys()
        self._publish_image_entries()
        self._publish_loaded_image_entries()
        self._publish_cellpose_value_options()
        self._publish_cell_type_options()
        self._publish_umap_options()
        self._publish_transcript_sources()
        self._publish_spatialdata_explorer()
        self._publish_cell_groups()
        if self._registration_mode_callback is not None:
            self._registration_mode_callback(True)
        self._update_scale_bar_visibility()

    def registration_session_ready(self, path, kind: str) -> None:
        """The registration layers are built (GUI thread)."""
        path = Path(path)
        log.info("Registration session ready (%s): %s", kind, path.name)
        self._publish_spatialdata_explorer()
        try:
            self.viewer.reset_view()
        except Exception:
            pass
        if self._registration_tab_callback is not None:
            self._registration_tab_callback()
        self._end_progress("dataset")
        self._end_progress(REGISTRATION_PROGRESS_KEY)
        if self._registration_dataset_loaded_callback is not None:
            try:
                self._registration_dataset_loaded_callback(path)
            except Exception:
                log.exception("Failed to publish successful registration store load")
        self._schedule_canvas_visibility_repair(REGISTRATION_DATASET)

    def leave_registration_session(self) -> None:
        """The registration session ended (GUI thread; called by the registration controller)."""
        left = getattr(self, "_left_panel_adapter", None)
        if left is not None:
            left.set_registration_mode(False)
        if self._registration_mode_callback is not None:
            self._registration_mode_callback(False)
        for key in list(self._registration_progress_keys):
            self._end_progress(key)
        self._registration_progress_keys.clear()
        self.datasets.pop(REGISTRATION_DATASET, None)
        if self.active_dataset == REGISTRATION_DATASET:
            self.active_dataset = None
            self._active_sdata = None
            self._active_images_sdata = None
            self._publish_spatialdata_explorer()
            self._update_scale_bar_visibility()
        if not self.datasets and self._datasets_changed_callback is not None:
            self._datasets_changed_callback([], None)

    def app_data_dir(self) -> Path:
        location = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        base = Path(location) if location else Path.home() / ".local" / "share"
        path = base / REGISTRATION_APP_DIR_NAME
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _pyramid_levels_from_element(self, elem) -> list[object]:
        """Return the (c, y, x) DataArrays of a stored image element, coarsest last."""
        return [ensure_cyx(cyx) for _name, cyx in image_scale_dataarrays(elem)]

    def _image_pyramid_cache_spec(self, image_key: str) -> tuple[str, dict[str, object]]:
        """Cache element key and expected marker attributes of an image's overview pyramid."""
        step = max(2, int(self.args.image_pyramid_downsample))
        cache_key = derived_image_pyramid_cache_key(image_key, step)
        expected: dict[str, object] = {
            "kind": "image_pyramid",
            "source_image_key": str(image_key),
            "downsample": int(step),
            "min_size": int(SYNTHETIC_IMAGE_PYRAMID_MIN_SIZE),
        }
        return cache_key, expected

    def _image_pyramid_cache_is_complete(self, image_key: str, *, dataset_name: str) -> bool:
        cache_key, expected = self._image_pyramid_cache_spec(image_key)
        return self._derived_cache_complete(
            "images", cache_key, expected, dataset_name=dataset_name
        )

    def _image_pyramid_cache_reusable(self, image_key: str, sdata, *, dataset_name: str) -> bool:
        """True when the stored overview cache is complete and readable: no write is needed.

        This is the exact condition under which :meth:`_ensure_image_pyramid_cache` reuses the
        cache instead of rebuilding it; it adopts the stored cache element into ``sdata``.
        """
        if not self._image_pyramid_cache_is_complete(image_key, dataset_name=dataset_name):
            return False
        cache_key, _expected = self._image_pyramid_cache_spec(image_key)
        return self._refresh_image_key_from_store(
            cache_key, dataset_name=dataset_name, target_sdata=sdata
        )

    def _ensure_image_pyramid_cache(
        self,
        image_key: str,
        image_elem,
        *,
        dataset_name: str | None = None,
        target_sdata=None,
        cancel_check=None,
    ) -> list[object]:
        """Ensure a materialized coarse-level pyramid exists for a single-scale image.

        Returns the coarse (c, y, x) levels (level 1..N, base excluded) read back
        from the persisted zarr cache, or [] if one could not be built. Building
        streams the full-resolution base once to write small mean-downsampled
        levels, so subsequent zoomed-out/mid views read tiny tiles instead of
        re-reading full-resolution chunks.
        """
        ds = str(dataset_name or self.active_dataset or "").upper()
        sdata = target_sdata if target_sdata is not None else self._active_sdata
        if sdata is None or not ds or da is None:
            return []
        if cancel_check is not None and cancel_check():
            return []

        step = max(2, int(self.args.image_pyramid_downsample))
        cache_key, expected = self._image_pyramid_cache_spec(image_key)
        if self._image_pyramid_cache_reusable(image_key, sdata, dataset_name=ds):
            return self._pyramid_levels_from_element(sdata.images[cache_key])

        base_cyx = ensure_cyx(get_scale0_dataarray(image_elem))
        levels = lazy_coarsened_pyramid(base_cyx.data, step=step, reducer=np.mean)
        if len(levels) == 0:
            return []

        coordinate_system, transform = raster_display_transformation(image_elem)
        channels = channel_labels(base_cyx)
        base_dtype = getattr(base_cyx, "dtype", None)
        pyramid_tree = self._datatree_from_levels(
            levels,
            dims=("c", "y", "x"),
            channels=channels,
            transform=transform,
            dtype=base_dtype,
            coordinate_system=coordinate_system,
        )
        Image2DModel.validate(pyramid_tree)
        if cancel_check is not None and cancel_check():
            return []
        with self._cache_write_lock:
            if cancel_check is not None and cancel_check():
                return []
            self._discard_derived_cache_before_write(
                "images", cache_key, dataset_name=ds, target_sdata=sdata
            )
            sdata.images[cache_key] = pyramid_tree
            self._set_status(
                f"{ds} writing image pyramid cache for {image_key} (downsample {step}x)..."
            )
            sdata.write_element(cache_key, overwrite=False)
            self._mark_derived_cache_complete(
                "images",
                cache_key,
                {**expected, "levels": int(len(levels))},
                dataset_name=ds,
            )
            self._refresh_image_key_from_store(
                cache_key, dataset_name=ds, target_sdata=sdata
            )
        log.info(
            "[%s] Built image pyramid cache images[%s] from images[%s] downsample=%sx levels=%s",
            ds,
            cache_key,
            image_key,
            step,
            len(levels),
        )
        return self._pyramid_levels_from_element(sdata.images[cache_key])

    def _display_scale_levels_for_image(
        self,
        image_key: str,
        sdata,
        *,
        build_cache: bool = True,
        dataset_name: str | None = None,
        target_sdata=None,
        cancel_check=None,
    ) -> tuple[list[tuple[str, object]], str]:
        """Return (scale_levels, source) for display: stored pyramid, or base plus
        a materialized coarse pyramid for single-scale images."""
        elem = sdata.images[image_key]
        stored = [(name, ensure_cyx(cyx)) for name, cyx in image_scale_dataarrays(elem)]
        if len(stored) == 0:
            return [], "none"
        if len(stored) > 1:
            completed = complete_image_pyramid_for_display(stored)
            source = "stored+overview" if len(completed) > len(stored) else "stored"
            return completed, source

        if da is not None and build_cache:
            try:
                coarse = self._ensure_image_pyramid_cache(
                    image_key,
                    elem,
                    dataset_name=dataset_name,
                    target_sdata=target_sdata,
                    cancel_check=cancel_check,
                )
            except Exception as exc:
                log.warning(
                    "[%s] Image pyramid cache build failed for %s (%s); using synthetic fallback.",
                    dataset_name or self.active_dataset,
                    image_key,
                    exc,
                )
                coarse = []
            if coarse:
                extended = stored + [(f"imgpyr{idx + 1}", cyx) for idx, cyx in enumerate(coarse)]
                return complete_image_pyramid_for_display(extended), "materialized"
        return stored, "single"

    def _prime_image_pyramid_caches(
        self,
        ds: str,
        sdata,
        only_keys: set[str] | None = None,
        *,
        target_sdata=None,
        cancel_check=None,
    ) -> None:
        """Pre-build materialized pyramids for single-scale images (worker-thread safe)."""
        if da is None or sdata is None:
            return
        try:
            image_keys = standalone_element_keys(sdata.images)
        except Exception:
            return
        if only_keys is not None:
            image_keys = [k for k in image_keys if k in only_keys]
        for position, image_key in enumerate(image_keys):
            if cancel_check is not None and cancel_check():
                return
            try:
                if len(image_scale_dataarrays(sdata.images[image_key])) > 1:
                    continue
                self._ensure_image_pyramid_cache(
                    image_key,
                    sdata.images[image_key],
                    dataset_name=ds,
                    target_sdata=target_sdata,
                    cancel_check=cancel_check,
                )
            except Exception as exc:
                log.warning("[%s] Could not build image pyramid cache for %s (%s)", ds, image_key, exc)
            finally:
                if len(image_keys) > 1:
                    self._report_progress("images", position + 1, len(image_keys), unit="images")

    def _default_visible_channels(self, labels: list[str]) -> set[str]:
        """Channels shown by default on load; the rest are loaded but hidden.

        Fewer simultaneously-visible additive layers means fewer per-frame reads
        and blend passes. Every channel stays a toggleable layer in napari.
        """
        configured = getattr(self.args, "visible_channels", None)
        if configured:
            wanted = {token.strip().lower() for token in str(configured).split(",") if token.strip()}
            selected = {label for label in labels if str(label).lower() in wanted}
            if selected:
                return selected
        for label in labels:
            if "dapi" in str(label).lower():
                return {label}
        return {labels[0]} if labels else set()

    def _add_image_layers(
        self,
        ds: str,
        sdata,
        x_transform,
        y_transform,
        only_channels: set[tuple[str, str]] | None = None,
        *,
        build_cache: bool = True,
    ) -> dict[str, int]:
        visible = not self.args.hide_images
        total_layers = 0
        failed_keys = 0

        try:
            image_keys = standalone_element_keys(sdata.images)
        except Exception as exc:
            log.warning("[%s] Could not enumerate images; skipping image loading (%s)", ds, exc)
            return {"layers": 0, "failed_keys": 0, "skipped": True}

        if only_channels is not None:
            wanted_keys = {k for k, _c in only_channels}
            image_keys = [k for k in image_keys if k in wanted_keys]

        if len(image_keys) == 0:
            log.info("[%s] No images found in SpatialData; continuing without image layers.", ds)
            return {"layers": 0, "failed_keys": 0, "skipped": True}

        for image_key in image_keys:
            try:
                scale_levels, image_source = self._display_scale_levels_for_image(
                    image_key, sdata, build_cache=build_cache
                )
                if len(scale_levels) == 0:
                    raise ValueError("image has no readable scale levels")

                base_scale_name, base_image_cyx = scale_levels[0]
                labels = channel_labels(base_image_cyx)
                default_visible = self._default_visible_channels(labels)

                x_coords = (
                    np.asarray(base_image_cyx.coords["x"].values)
                    if "x" in base_image_cyx.coords
                    else None
                )
                y_coords = (
                    np.asarray(base_image_cyx.coords["y"].values)
                    if "y" in base_image_cyx.coords
                    else None
                )
                # Standalone images are native-frame only (standalone_element_keys),
                # so the dataset's pixel->micron transform places every one.
                affine = build_napari_affine_from_px_to_um(
                    x_transform=x_transform,
                    y_transform=y_transform,
                    x_coords=x_coords,
                    y_coords=y_coords,
                )

                for chan_idx, chan_name in enumerate(labels):
                    if only_channels is not None and (image_key, str(chan_name)) not in only_channels:
                        continue
                    layer_name = make_layer_name(ds, "image", image_key, chan_name)
                    channel_levels = [
                        image_cyx.isel(c=chan_idx).data
                        for _scale_name, image_cyx in scale_levels
                    ]
                    pyramid_source = image_source
                    if len(channel_levels) == 1:
                        channel_levels = lazy_subsampled_pyramid(channel_levels[0])
                        pyramid_source = "synthetic" if len(channel_levels) > 1 else "single"

                    multiscale = len(channel_levels) > 1
                    ch_data = channel_levels if multiscale else channel_levels[0]
                    cmap = image_colormap_for_channel(chan_name, chan_idx, platform=ds)
                    # Explicitly-selected channels are shown; the startup "all"
                    # load only shows the default (DAPI-like) channel.
                    if only_channels is not None:
                        chan_visible = visible
                    else:
                        chan_visible = visible and (chan_name in default_visible)

                    add_kwargs = dict(
                        name=layer_name,
                        affine=affine,
                        colormap=cmap,
                        blending="additive",
                        cache=NAPARI_DASK_CACHE_ENABLED,
                        opacity=self.args.image_opacity,
                        visible=chan_visible,
                    )
                    dataset_config = self.datasets.get(ds)
                    store_path = (
                        dataset_config.zarr_path
                        if dataset_config is not None
                        else getattr(sdata, "path", None)
                    )
                    source = SpatialImageSource(
                        store_path=(
                            str(Path(store_path).resolve()) if store_path is not None else ""
                        ),
                        platform=str(ds).upper(),
                        image_key=image_key,
                        channel=str(chan_name),
                        coordinate_frame="native",
                    )
                    add_kwargs["metadata"] = {"spatialdata_image_source": source}
                    if multiscale:
                        add_kwargs["multiscale"] = True

                    contrast_limits = contrast_limits_from_dtype(channel_levels[0])
                    if contrast_limits is not None:
                        add_kwargs["contrast_limits"] = contrast_limits

                    self.viewer.add_image(ch_data, **add_kwargs)
                    total_layers += 1
                    shapes = [tuple(int(axis) for axis in level.shape) for level in channel_levels]
                    base_chunks = getattr(channel_levels[0], "chunksize", None) or getattr(
                        channel_levels[0], "chunks", None
                    )
                    log.info(
                        "[%s] Added image layer %s from %s levels=%s source=%s base=%s dtype=%s "
                        "base_shape=%s base_chunks=%s nchan=%s",
                        ds,
                        layer_name,
                        image_key,
                        len(channel_levels),
                        pyramid_source,
                        base_scale_name,
                        getattr(channel_levels[0], "dtype", "unknown"),
                        shapes[0] if shapes else None,
                        base_chunks,
                        len(labels),
                    )
                    log.debug("[%s] Image layer %s level shapes=%s", ds, layer_name, shapes)
            except Exception as exc:
                failed_keys += 1
                log.warning(
                    "[%s] Skipping image key '%s' due to load error (%s)",
                    ds,
                    image_key,
                    exc,
                )
                continue

        return {"layers": total_layers, "failed_keys": failed_keys, "skipped": False}

    def _label_key_for_shape_key(self, shape_key: str) -> str:
        shape_key = str(shape_key)
        if self._active_sdata is not None and shape_key in self._active_sdata.labels:
            return shape_key
        return f"{shape_key}_labels"

    def _read_labels_from_store(self, dataset_name: str | None = None):
        ds = str(dataset_name or self.active_dataset or "").upper()
        if not ds:
            return None
        return sd.read_zarr(str(self._dataset_store_path(ds)), selection=("labels",))

    def _read_images_from_store(self, dataset_name: str | None = None):
        ds = str(dataset_name or self.active_dataset or "").upper()
        if not ds:
            return None
        return sd.read_zarr(str(self._dataset_store_path(ds)), selection=("images",))

    def _read_shapes_from_store(self):
        if self.active_dataset is None:
            return None
        cfg = self.datasets[self.active_dataset]
        return sd.read_zarr(str(cfg.zarr_path), selection=("shapes",))

    def _refresh_label_key_from_store(
        self, label_key: str, *, dataset_name: str | None = None, target_sdata=None
    ) -> bool:
        sdata = target_sdata if target_sdata is not None else self._active_sdata
        if sdata is None:
            return False
        labels_sdata = self._read_labels_from_store(dataset_name)
        if labels_sdata is None or label_key not in labels_sdata.labels:
            return False
        sdata.labels[label_key] = labels_sdata.labels[label_key]
        return True

    def _refresh_image_key_from_store(
        self, image_key: str, *, dataset_name: str | None = None, target_sdata=None
    ) -> bool:
        sdata = target_sdata if target_sdata is not None else self._active_sdata
        if sdata is None:
            return False
        images_sdata = self._read_images_from_store(dataset_name)
        if images_sdata is None or image_key not in images_sdata.images:
            return False
        sdata.images[image_key] = images_sdata.images[image_key]
        return True

    def _derived_cache_path(
        self, element_type: str, key: str, dataset_name: str | None = None
    ) -> Path | None:
        ds = str(dataset_name or self.active_dataset or "").upper()
        if not ds:
            return None
        return self._dataset_store_path(ds) / str(element_type) / str(key)

    def _remove_label_from_parent_metadata(
        self, label_key: str, dataset_name: str | None = None
    ):
        ds = str(dataset_name or self.active_dataset or "").upper()
        if not ds:
            return
        labels_path = self.datasets[ds].zarr_path / "labels"
        if not labels_path.exists():
            return
        try:
            group = zarr.open_group(str(labels_path), mode="a")
            labels = group.attrs.get("labels", None)
            if isinstance(labels, list) and label_key in labels:
                group.attrs["labels"] = [name for name in labels if name != label_key]
        except Exception as exc:
            log.debug("[%s] Could not update labels metadata for %s (%s)", self.active_dataset, label_key, exc)

    def _discard_derived_cache_before_write(
        self,
        element_type: str,
        key: str,
        *,
        dataset_name: str | None = None,
        target_sdata=None,
    ):
        """Remove a stale private cache so SpatialData can write it fresh."""
        if not is_derived_cache_key(key):
            raise ValueError(f"Refusing to delete non-derived cache element: {key}")
        sdata = target_sdata if target_sdata is not None else self._active_sdata
        if sdata is None:
            return

        collection = None
        if element_type == "labels":
            collection = sdata.labels
        elif element_type == "images":
            collection = sdata.images
        if collection is not None and key in collection:
            try:
                del collection[key]
            except Exception:
                pass

        path = self._derived_cache_path(element_type, key, dataset_name)
        if path is None or not path.exists():
            return
        if not path.is_dir():
            raise ValueError(f"Refusing to delete non-directory derived cache path: {path}")
        shutil.rmtree(path)
        if element_type == "labels":
            self._remove_label_from_parent_metadata(key, dataset_name)
        log.info("[%s] Removed stale derived cache %s/%s before rewrite", self.active_dataset, element_type, key)

    def _derived_cache_attrs(
        self, element_type: str, key: str, dataset_name: str | None = None
    ) -> dict:
        path = self._derived_cache_path(element_type, key, dataset_name)
        if path is None or not path.exists():
            return {}
        try:
            group = zarr.open_group(str(path), mode="r")
            value = group.attrs.get(DERIVED_CACHE_ATTR, {})
            return dict(value) if isinstance(value, dict) else {}
        except Exception:
            return {}

    def _derived_cache_complete(
        self,
        element_type: str,
        key: str,
        expected: dict[str, object],
        dataset_name: str | None = None,
    ) -> bool:
        if bool(getattr(self.args, "overwrite_derived_caches", False)):
            return False
        attrs = self._derived_cache_attrs(element_type, key, dataset_name)
        if not attrs.get("complete"):
            return False
        if attrs.get("version") != DERIVED_CACHE_VERSION:
            return False
        for expected_key, expected_value in expected.items():
            if attrs.get(expected_key) != expected_value:
                return False
        return True

    def _mark_derived_cache_complete(
        self,
        element_type: str,
        key: str,
        attrs: dict[str, object],
        dataset_name: str | None = None,
    ):
        path = self._derived_cache_path(element_type, key, dataset_name)
        if path is None:
            return
        group = zarr.open_group(str(path), mode="a")
        payload = {
            "version": DERIVED_CACHE_VERSION,
            "complete": True,
            **attrs,
        }
        group.attrs[DERIVED_CACHE_ATTR] = payload

    def _raster_scale_levels(self, elem) -> list[tuple[str, object]]:
        levels: list[tuple[str, object]] = []
        for scale_name, scale_da in image_scale_dataarrays(elem):
            if hasattr(scale_da, "dims"):
                for dim in ("z", "Z"):
                    if dim in scale_da.dims:
                        if int(scale_da.sizes[dim]) != 1:
                            raise ValueError(
                                f"Unsupported raster dims with non-singleton {dim}: "
                                f"{tuple(str(d) for d in scale_da.dims)}"
                            )
                        scale_da = scale_da.isel({dim: 0}, drop=True)
                dims = tuple(str(d) for d in scale_da.dims)
                if "c" in dims and "y" in dims and "x" in dims:
                    scale_da = scale_da.transpose("c", "y", "x")
                elif "y" in dims and "x" in dims:
                    scale_da = scale_da.transpose("y", "x")

            level_data = scale_da.data if hasattr(scale_da, "data") else scale_da
            if len(getattr(level_data, "shape", ())) in (2, 3):
                levels.append((str(scale_name), level_data))
        return levels

    def _napari_affine_from_element(self, elem) -> np.ndarray:
        """Napari affine of the raster's stored transformation.

        ``global`` when present, otherwise the MerXen alignment frame of an
        aligned raster (see :func:`raster_display_transformation`).
        """
        _coordinate_system, tf = raster_display_transformation(elem)
        return napari_affine_from_transformation(tf)

    def _label_display_affine(self, label_elem) -> np.ndarray:
        """Napari affine for a label raster, kept consistent with the images.

        Labels are rasterized on the morphology image's pixel grid, so their
        pixel->micron scale must match the image layers (and the transcripts),
        which the viewer derives from the resolved dataset ``pixel_size``
        (:meth:`resolve_dataset_mask_affine`). We deliberately do NOT trust the
        transformation stored on the label element: some upstream writers stamp
        Xenium masks with a MERSCOPE-default 0.108 um/px scale even though the
        raster is on the 0.2125 um/px Xenium grid, which shrinks the masks to
        the top-left quadrant of the image. Rebuilding the affine from the
        resolved pixel_size and the label's own (pixel-index) coordinates fixes
        that and is a no-op for MERSCOPE, where the two already agree.

        The exception is a MerXen aligned raster (``*_aligned_nonrigid_labels``
        in a MERSCOPE store). It is resampled onto the Xenium pixel grid and
        maps only to the alignment frame, so it is placed by that stored
        transformation (Xenium pixel size), like the aligned shapes and
        transcripts whose coordinates are already in that frame.
        """
        aligned_transform = aligned_raster_transformation(label_elem)
        if aligned_transform is not None:
            return napari_affine_from_transformation(aligned_transform)
        if self._x_transform is None or self._y_transform is None:
            return self._napari_affine_from_element(label_elem)
        try:
            da_2d = get_scale0_dataarray(label_elem)
            coords = getattr(da_2d, "coords", {})
            x_coords = np.asarray(coords["x"].values) if "x" in coords else None
            y_coords = np.asarray(coords["y"].values) if "y" in coords else None
        except Exception as exc:
            log.warning(
                "[%s] Could not read label grid coords for %s (%s); "
                "falling back to stored transform.",
                self.active_dataset,
                getattr(label_elem, "name", "<label>"),
                exc,
            )
            return self._napari_affine_from_element(label_elem)
        return build_napari_affine_from_px_to_um(
            x_transform=self._x_transform,
            y_transform=self._y_transform,
            x_coords=x_coords,
            y_coords=y_coords,
        )

    def _image_grid_for_labels(self) -> tuple[tuple[int, int], tuple[int, int], np.ndarray, Affine]:
        if self.active_dataset is None:
            raise RuntimeError("No active dataset.")
        ds = self.active_dataset
        self._ensure_images_loaded(ds)
        if self._active_images_sdata is None or len(self._active_images_sdata.images) == 0:
            raise RuntimeError("Cannot build labels without an image grid.")
        if self._x_transform is None or self._y_transform is None:
            raise RuntimeError("Image transform is not initialized.")

        # Size the label grid to a REAL image, never a derived cache. Derived
        # image caches (e.g. ``_napari_compare_imgpyr__..._ds4``, transcript
        # density) sort first by their ``_`` prefix, so a plain
        # ``next(iter(...))`` would pick a downsampled cache and rasterize every
        # mask onto a too-small grid -- clipping all cells outside the top-left.
        # Aligned images (MerXen ``*_aligned_nonrigid``) sit on the Xenium grid
        # in another frame, so the dataset pixel transform does not place them.
        real_image_keys = [
            k for k in self._active_images_sdata.images.keys() if not is_derived_cache_key(k)
        ]
        image_key = next(
            (
                k
                for k in real_image_keys
                if aligned_raster_transformation(self._active_images_sdata.images[k]) is None
            ),
            real_image_keys[0] if real_image_keys else None,
        )
        if image_key is None:
            raise RuntimeError(
                "Cannot build labels: no non-derived image found to size the grid "
                f"(images: {sorted(self._active_images_sdata.images.keys())})."
            )
        base_image_cyx = ensure_cyx(get_scale0_dataarray(self._active_images_sdata.images[image_key]))
        height = int(base_image_cyx.sizes["y"])
        width = int(base_image_cyx.sizes["x"])

        x_coords = np.asarray(base_image_cyx.coords["x"].values) if "x" in base_image_cyx.coords else None
        y_coords = np.asarray(base_image_cyx.coords["y"].values) if "y" in base_image_cyx.coords else None
        napari_affine = affine_matrix_from_px_to_um(
            x_transform=self._x_transform,
            y_transform=self._y_transform,
            x_coords=x_coords,
            y_coords=y_coords,
        )
        spatialdata_affine = Affine(
            [
                [float(napari_affine[1, 1]), float(napari_affine[1, 0]), float(napari_affine[1, 2])],
                [float(napari_affine[0, 1]), float(napari_affine[0, 0]), float(napari_affine[0, 2])],
                [0.0, 0.0, 1.0],
            ],
            input_axes=("x", "y"),
            output_axes=("x", "y"),
        )

        chunk = int(self.args.label_chunk_size)
        chunks = (min(chunk, height), min(chunk, width))
        return (height, width), chunks, napari_affine, spatialdata_affine

    def _create_label_element(
        self,
        label_key: str,
        shape: tuple[int, int],
        chunks: tuple[int, int],
        transform: Affine,
        dtype=np.uint32,
    ):
        if da is None:
            raise RuntimeError("dask is required to create lazy label arrays.")
        data = da.zeros(shape, chunks=chunks, dtype=dtype)
        label_da = xr.DataArray(data, dims=("y", "x"))
        return Labels2DModel.parse(label_da, transformations={"global": transform})

    def _write_empty_label_element(
        self,
        label_key: str,
        shape: tuple[int, int],
        chunks: tuple[int, int],
        transform: Affine,
        overwrite: bool,
        dtype=np.uint32,
    ):
        if self._active_sdata is None:
            raise RuntimeError("No active SpatialData object.")
        label_elem = self._create_label_element(label_key, shape, chunks, transform, dtype=dtype)
        self._active_sdata.labels[label_key] = label_elem
        self._active_sdata.write_element(label_key, overwrite=overwrite)

    def _label_ids_for_shapes(self, gdf):
        """Return ``(id_series, dtype)`` giving each polygon its raster label id.

        The raster pixel value must equal the segmentation *instance id* -- the
        value the transcript ``assignment`` column, the clustering table's
        instance key, and the per-cell value tables all join on -- so the
        cell-type and per-cell-value overlays colour the right cell. We therefore
        label each polygon with its own GeoDataFrame index value (the instance
        id) rather than a positional counter.

        ``id_series`` is indexed by ``gdf.index`` so a chunk's candidates can be
        looked up directly. ``dtype`` is the smallest unsigned integer that holds
        every id. Note id ``0`` collides with the raster background and renders
        transparent; no real segmentation annotates cell ``0`` (proseg/cellpose
        reserve it, merscope ids are large), so this is harmless.
        """
        index = pd.Series(np.asarray(gdf.index), index=gdf.index)
        numeric = pd.to_numeric(index, errors="coerce")
        is_integer_ids = (
            len(numeric) > 0
            and numeric.notna().all()
            and (numeric >= 0).all()
            and np.array_equal(numeric.to_numpy(), np.floor(numeric.to_numpy()))
        )
        if is_integer_ids:
            ids = numeric.astype("int64")
        else:
            # Non-numeric / negative index (e.g. exotic string ids): fall back to
            # compact 1..N codes. Cell-type colouring can only join when the ids
            # are numeric, so warn rather than silently mis-colour.
            log.warning(
                "Shapes index is not a non-negative integer id; rasterizing with "
                "positional codes. Cell-type colouring may not join for this mask."
            )
            ids = pd.Series(pd.factorize(np.asarray(gdf.index))[0] + 1, index=gdf.index)
        max_id = int(ids.max()) if len(ids) else 0
        dtype = np.uint32 if max_id <= np.iinfo(np.uint32).max else np.uint64
        return ids.astype(dtype), dtype

    def _label_cache_attrs(self, label_key: str) -> dict:
        if self.active_dataset is None:
            return {}
        cfg = self.datasets[self.active_dataset]
        label_path = cfg.zarr_path / "labels" / label_key
        if not label_path.exists():
            return {}
        try:
            group = zarr.open_group(str(label_path), mode="r")
            value = group.attrs.get(LABEL_CACHE_ATTR, {})
            return dict(value) if isinstance(value, dict) else {}
        except Exception:
            return {}

    def _vendor_label_marker(self, label_key: str) -> dict | None:
        """The vendor-labels alias marker of ``label_key``, or ``None``."""
        attrs = self._label_cache_attrs(label_key)
        return attrs if is_vendor_label_marker(attrs) else None

    def _refuse_vendor_label_write(self, label_key: str, action: str) -> None:
        """Raise if ``label_key`` is a MerXen-managed vendor-label alias."""
        if self._vendor_label_marker(label_key) is not None:
            raise ValueError(
                f"Refusing to {action} '{label_key}': it is a MerXen-managed alias of "
                "vendor label payloads (source: vendor_labels) and is never rewritten."
            )

    def _resolve_vendor_label_alias(self, label_key: str, shape_key: str, marker: dict) -> str:
        """Use a vendor-label alias as stored; never rebuild it.

        A complete alias for ``shape_key`` is returned as-is. A stale or
        incomplete one falls back to the vendor element it names
        (``source_label_key``), displayed directly. Nothing is written.
        """
        alias_ok = bool(marker.get("complete")) and marker.get("source_shape_key") == str(shape_key)
        if alias_ok and (
            label_key in self._active_sdata.labels or self._refresh_label_key_from_store(label_key)
        ):
            return label_key
        source = marker.get("source_label_key")
        if isinstance(source, str) and source and (
            source in self._active_sdata.labels or self._refresh_label_key_from_store(source)
        ):
            log.warning(
                "[%s] Vendor label alias %s is stale for %s; displaying vendor labels %s directly.",
                self.active_dataset,
                label_key,
                shape_key,
                source,
            )
            return source
        raise ValueError(
            f"Vendor label alias '{label_key}' is stale and its source labels "
            f"'{source}' are missing; refusing to rebuild a MerXen-managed alias."
        )

    def _label_cache_is_complete(self, label_key: str, shape_key: str) -> bool:
        attrs = self._label_cache_attrs(label_key)
        return bool(
            attrs.get("complete")
            and attrs.get("source_shape_key") == str(shape_key)
            # v2 rasterizes with true instance ids (v1 used positional id+1, which
            # mis-joined the cell-type overlay); force a rebuild of v1 caches.
            and attrs.get("version") == 2
            and self._label_cache_matches_pixel_transform(label_key)
        )

    def _active_pixel_transform_is_merscope_affine(self) -> bool:
        """Whether the active dataset places pixels through the MERSCOPE affine.

        Only that transform changes source (CSV vs. the store's own transform vs.
        the fallback), so only it can leave a cached label raster misplaced.
        """
        spec = self._dataset_platform_spec(self.active_dataset)
        return spec is not None and spec.pixel_transform == PIXEL_TRANSFORM_MERSCOPE_AFFINE

    def _label_cache_matches_pixel_transform(self, label_key: str) -> bool:
        """Whether a cached label raster still lines up with the current transform.

        Shapes are rasterized through the pixel->micron transform in force at
        build time, and the raster is displayed through the current one
        (:meth:`_label_display_affine`). When the two place the raster grid more
        than ``LABEL_CACHE_TRANSFORM_TOLERANCE_UM`` apart, the cached masks would
        be drawn away from their shapes, so the cache is stale. Only MERSCOPE
        transforms changed source (CSV vs. the store's own transform vs. the
        0.108 um/px fallback); Xenium caches and labels without a readable
        transformation are left to the existing checks. A MerXen aligned label
        raster is displayed through its own stored transformation, so it always
        matches and is never rebuilt on the MERSCOPE grid.
        """
        sdata = self._active_sdata
        if not self._active_pixel_transform_is_merscope_affine():
            return True
        if sdata is None or self._x_transform is None or self._y_transform is None:
            return True
        try:
            label_elem = sdata.labels[label_key]
            stored = self._napari_affine_from_element(label_elem)
            height, width = (int(axis) for axis in get_scale0_dataarray(label_elem).shape[-2:])
        except Exception:
            return True
        current = self._label_display_affine(label_elem)
        corners = np.array(
            [
                [0.0, 0.0, max(height - 1, 0), max(height - 1, 0)],
                [0.0, max(width - 1, 0), 0.0, max(width - 1, 0)],
                [1.0, 1.0, 1.0, 1.0],
            ]
        )
        drift_um = float(np.max(np.linalg.norm(((current - stored) @ corners)[:2], axis=0)))
        if not np.isfinite(drift_um) or drift_um > LABEL_CACHE_TRANSFORM_TOLERANCE_UM:
            log.info(
                "[%s] Label cache %s was rasterized with a pixel->micron transform that "
                "places it up to %.2f um from the current one; rebuilding it.",
                self.active_dataset,
                label_key,
                drift_um,
            )
            return False
        return True

    def _derived_label_cache_matches_source(self, cache_key: str, label_key: str, sdata) -> bool:
        """Whether a derived label cache was built from the current source raster.

        Outline and pyramid caches copy their source label's transformation, so
        a MERSCOPE source rebuilt under a different pixel->micron transform
        (see :meth:`_label_cache_matches_pixel_transform`) leaves them with a
        transformation that no longer matches.
        """
        if not self._active_pixel_transform_is_merscope_affine():
            return True
        try:
            cache_affine = self._napari_affine_from_element(sdata.labels[cache_key])
            source_affine = self._napari_affine_from_element(sdata.labels[label_key])
        except Exception:
            return True
        return bool(np.allclose(cache_affine, source_affine, rtol=0.0, atol=1e-9))

    def _mark_label_cache_complete(self, label_key: str, shape_key: str, shape: tuple[int, int], chunks: tuple[int, int]):
        if self.active_dataset is None:
            return
        self._refuse_vendor_label_write(label_key, "re-mark label cache")
        cfg = self.datasets[self.active_dataset]
        label_path = cfg.zarr_path / "labels" / label_key
        group = zarr.open_group(str(label_path), mode="a")
        group.attrs[LABEL_CACHE_ATTR] = {
            "version": 2,
            "complete": True,
            "source_shape_key": str(shape_key),
            "shape": [int(shape[0]), int(shape[1])],
            "chunks": [int(chunks[0]), int(chunks[1])],
        }

    def _discard_label_cache_before_write(self, label_key: str, shape_key: str):
        if self._active_sdata is None:
            return
        path = self._derived_cache_path("labels", label_key)
        if path is None or not path.exists():
            return

        attrs = self._label_cache_attrs(label_key)
        if is_vendor_label_marker(attrs):
            # MerXen hardlinks vendor label payloads into these aliases: deleting
            # the directory would unlink the vendor arrays' second name.
            raise ValueError(
                f"Refusing to delete label element '{label_key}': it is a MerXen-managed "
                "alias of vendor label payloads (source: vendor_labels)."
            )
        generated_name = str(label_key) == f"{shape_key}_labels"
        has_matching_cache_attr = attrs.get("source_shape_key") == str(shape_key)
        explicit_overwrite = bool(getattr(self.args, "overwrite_labels", False))
        if not (generated_name or has_matching_cache_attr or explicit_overwrite):
            raise ValueError(
                f"Refusing to delete existing label element '{label_key}'. "
                "Pass --overwrite-labels if this should be rebuilt."
            )

        if label_key in self._active_sdata.labels:
            try:
                del self._active_sdata.labels[label_key]
            except Exception:
                pass
        if not path.is_dir():
            raise ValueError(f"Refusing to delete non-directory label cache path: {path}")
        shutil.rmtree(path)
        self._remove_label_from_parent_metadata(label_key)
        log.info("[%s] Removed stale label cache %s before rewrite", self.active_dataset, label_key)

    def _rasterize_label_payload(
        self,
        shape_key: str,
        label_key: str,
        shape: tuple[int, int],
        chunk_shape: tuple[int, int],
        napari_affine: np.ndarray,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> int:
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        sdata = self._active_sdata
        ds = self.active_dataset
        if sdata is None or ds is None:
            return 0
        if shape_key not in sdata.shapes:
            raise KeyError(f"Shape key '{shape_key}' not found in current dataset.")
        self._refuse_vendor_label_write(label_key, "rasterize into")

        cfg = self.datasets[ds]
        label_path = cfg.zarr_path / "labels" / label_key / "s0"
        label_arr = zarr.open(str(label_path), mode="r+")
        inv_affine = np.linalg.inv(np.asarray(napari_affine, dtype=float))
        # Keep the true index: each polygon is rasterized with its own instance id
        # so the raster pixel value == the join key used by the cell-type overlay.
        gdf = sdata.shapes[shape_key]
        label_series, id_dtype = self._label_ids_for_shapes(gdf)

        height, width = shape
        chunk_h, chunk_w = chunk_shape
        total_chunks = int(np.ceil(height / chunk_h) * np.ceil(width / chunk_w))
        touched_chunks = 0
        written_cells = 0
        processed = 0
        t0 = time.time()

        for y0 in range(0, height, chunk_h):
            self._raise_if_task_cancelled(cancel_check, expected_dataset)
            y1 = min(y0 + chunk_h, height)
            for x0 in range(0, width, chunk_w):
                self._raise_if_task_cancelled(cancel_check, expected_dataset)
                x1 = min(x0 + chunk_w, width)
                processed += 1
                bounds = pixel_window_global_bounds(napari_affine, y0, y1, x0, x1)
                candidates = query_geometries_for_bounds(gdf, bounds)
                if len(candidates) == 0:
                    continue

                ids = label_series.loc[candidates.index].to_numpy()
                tile = rasterize_geometries_chunk(
                    candidates.geometry,
                    ids,
                    shape=(y1 - y0, x1 - x0),
                    inv_affine=inv_affine,
                    y0=y0,
                    x0=x0,
                    dtype=id_dtype,
                )
                if np.any(tile):
                    label_arr[y0:y1, x0:x1] = tile
                    touched_chunks += 1
                    written_cells += int(np.count_nonzero(tile))

                if processed % 10 == 0:
                    elapsed = time.time() - t0
                    self._set_status(
                        f"{ds} building labels {shape_key}: chunk {processed:,}/{total_chunks:,}, "
                        f"written_chunks={touched_chunks:,}, elapsed={elapsed:.1f}s"
                    )

        log.info(
            "[%s] Rasterized labels[%s] from shapes[%s]: shape=%s chunks=%s touched_chunks=%s nonzero_pixels=%s",
            ds,
            label_key,
            shape_key,
            shape,
            chunk_shape,
            f"{touched_chunks:,}",
            f"{written_cells:,}",
        )
        return int(len(gdf))

    def ensure_label_for_shape_key(
        self,
        shape_key: str,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> str:
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        if self._active_sdata is None or self.active_dataset is None:
            raise RuntimeError("No active dataset.")

        label_key = self._label_key_for_shape_key(shape_key)
        vendor = self._vendor_label_marker(label_key)
        if vendor is not None:
            # Even --overwrite-labels never rebuilds a vendor-label alias.
            return self._resolve_vendor_label_alias(label_key, shape_key, vendor)
        exact_existing_label = label_key == str(shape_key)
        if (
            (not self.args.overwrite_labels)
            and exact_existing_label
            and label_key in self._active_sdata.labels
        ):
            return label_key
        if (
            (not self.args.overwrite_labels)
            and exact_existing_label
            and self._refresh_label_key_from_store(label_key)
        ):
            return label_key
        if (
            (not self.args.overwrite_labels)
            and self._refresh_label_key_from_store(label_key)
            and self._label_cache_is_complete(label_key, shape_key)
        ):
            return label_key

        # Never touch the store for a shape it does not have: the discard and the
        # empty-element write below would otherwise leave a marker-less, all-
        # background label shell behind (and a duplicate ome.labels entry) before
        # rasterization notices the shape is missing.
        if shape_key not in self._active_sdata.shapes:
            shapes_sdata = self._read_shapes_from_store()
            if shapes_sdata is not None and shape_key in shapes_sdata.shapes:
                self._active_sdata.shapes[shape_key] = shapes_sdata.shapes[shape_key]
        if shape_key not in self._active_sdata.shapes:
            raise KeyError(f"Shape key '{shape_key}' not found in current dataset.")

        mem_before = memory_snapshot_gb()
        t0 = time.time()
        self._set_status(f"{self.active_dataset} building labels for {shape_key}...")
        shape, chunks, napari_affine, spatialdata_affine = self._image_grid_for_labels()
        # Size the raster dtype to the mask's instance ids (uint32, or uint64 for
        # large ids such as merscope EntityIDs) so pixel values are never truncated.
        id_dtype = np.uint32
        if shape_key in self._active_sdata.shapes:
            _label_series, id_dtype = self._label_ids_for_shapes(self._active_sdata.shapes[shape_key])
        self._discard_label_cache_before_write(label_key, shape_key)
        self._write_empty_label_element(
            label_key=label_key,
            shape=shape,
            chunks=chunks,
            transform=spatialdata_affine,
            overwrite=False,
            dtype=id_dtype,
        )
        n_labels = self._rasterize_label_payload(
            shape_key=shape_key,
            label_key=label_key,
            shape=shape,
            chunk_shape=chunks,
            napari_affine=napari_affine,
            cancel_check=cancel_check,
            expected_dataset=expected_dataset,
        )
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        self._mark_label_cache_complete(label_key, shape_key, shape, chunks)
        self._refresh_label_key_from_store(label_key)
        mem_after = memory_snapshot_gb()
        elapsed = time.time() - t0
        log.info(
            "[%s] Built cached label layer %s from %s labels in %.1fs | RSS %.1f->%.1f GB",
            self.active_dataset,
            label_key,
            f"{n_labels:,}",
            elapsed,
            mem_before["rss_gb"],
            mem_after["rss_gb"],
        )
        return label_key

    def _datatree_from_levels(
        self,
        levels: list[object],
        dims: tuple[str, ...],
        transform,
        channels: list[str] | None = None,
        dtype=None,
        coordinate_system: str = "global",
    ):
        if da is None:
            raise RuntimeError("dask is required to build derived raster caches.")
        arrays = []
        for level in levels:
            arr = da.asarray(level)
            if dtype is not None:
                arr = arr.astype(dtype)
            arrays.append(arr)
        tree = dask_arrays_to_datatree(arrays, dims=dims, channels=channels)
        set_transformation(tree, {str(coordinate_system): transform}, set_all=True)
        return tree

    def _ensure_label_outline_cache(
        self,
        label_key: str,
        width: int,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> str:
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        sdata = self._active_sdata
        ds = self.active_dataset
        if sdata is None or ds is None:
            raise RuntimeError("No active dataset.")
        if is_derived_cache_key(label_key):
            return label_key

        width = max(1, int(width))
        cache_key = derived_outline_cache_key(label_key, width)
        expected = {
            "kind": "label_outline",
            "source_label_key": str(label_key),
            "width": int(width),
            "min_size": int(LABEL_OUTLINE_PYRAMID_MIN_SIZE),
            "tile_size": int(RASTER_DISPLAY_TILE_SIZE),
            "pyramid_mode": "coverage_mean_v1",
            "value_max": int(OUTLINE_COVERAGE_MAX),
        }
        if (
            not bool(getattr(self.args, "overwrite_labels", False))
            and self._derived_cache_complete(
                "labels", cache_key, expected, dataset_name=ds
            )
            and self._refresh_label_key_from_store(
                cache_key, dataset_name=ds, target_sdata=sdata
            )
            and self._derived_label_cache_matches_source(cache_key, label_key, sdata)
        ):
            return cache_key

        if label_key not in sdata.labels:
            if not self._refresh_label_key_from_store(
                label_key, dataset_name=ds, target_sdata=sdata
            ):
                raise KeyError(f"Label key '{label_key}' not found in current dataset.")

        label_elem = sdata.labels[label_key]
        label_scale_levels = [
            (scale_name, level_data)
            for scale_name, level_data in self._raster_scale_levels(label_elem)
            if len(getattr(level_data, "shape", ())) == 2
        ]
        if len(label_scale_levels) == 0:
            raise ValueError(f"Expected 2D labels for {label_key}, found no readable 2D scale levels")

        # Always derive the pyramid from the finest label level. Averaging its
        # binary outline records the fractional line coverage at coarse scales;
        # independently tracing stored label levels would make every coarse
        # boundary pixel fully opaque and visually much too thick.
        outline_levels = lazy_outline_pyramid(label_scale_levels[0][1], width=width)
        source = "coverage_mean"

        # Outline caches inherit the source mask's chunks by default. Those can
        # be several thousand pixels wide, making a small pan decompress far
        # more data than the new viewport needs. Use bounded display tiles at
        # every level for steadier latency in both directions.
        outline_levels = rechunk_raster_levels_for_display(outline_levels)

        coordinate_system, tf = raster_display_transformation(label_elem)
        outline_tree = self._datatree_from_levels(
            outline_levels,
            dims=("y", "x"),
            transform=tf,
            dtype=np.uint8,
            coordinate_system=coordinate_system,
        )
        Labels2DModel.validate(outline_tree)
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        with self._cache_write_lock:
            self._raise_if_task_cancelled(cancel_check, expected_dataset)
            self._discard_derived_cache_before_write(
                "labels", cache_key, dataset_name=ds, target_sdata=sdata
            )
            sdata.labels[cache_key] = outline_tree
            self._set_status(f"{ds} writing cached outline pyramid for {label_key}...")
            sdata.write_element(cache_key, overwrite=False)
            self._mark_derived_cache_complete(
                "labels",
                cache_key,
                {
                    **expected,
                    "source": source,
                    "levels": int(len(outline_levels)),
                    "source_shapes": [
                        [int(axis) for axis in getattr(level_data, "shape")]
                        for _scale_name, level_data in label_scale_levels
                    ],
                },
                dataset_name=ds,
            )
            self._refresh_label_key_from_store(
                cache_key, dataset_name=ds, target_sdata=sdata
            )
        log.info(
            "[%s] Built cached outline pyramid labels[%s] from labels[%s] levels=%s source=%s width=%s",
            self.active_dataset,
            cache_key,
            label_key,
            len(outline_levels),
            source,
            width,
        )
        return cache_key

    def _prepare_label_outline_display(
        self,
        label_key: str,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> dict[str, object] | None:
        """Build/refresh the outline pyramid and gather display data (thread-safe).

        This does the heavy work (outline pyramid build + zarr I/O + lazy scale
        reads) but performs no napari layer operations, so it is safe to call
        from a worker thread. Pair it with :meth:`_finish_label_layer` on the GUI
        thread.
        """
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        sdata = self._active_sdata
        ds = self.active_dataset
        if sdata is None or ds is None:
            return None
        if label_key not in sdata.labels:
            if not self._refresh_label_key_from_store(
                label_key, dataset_name=ds, target_sdata=sdata
            ):
                raise KeyError(f"Label key '{label_key}' not found in current dataset.")

        outline_width = max(1, int(self.args.label_contour_width))
        display_label_key = self._ensure_label_outline_cache(
            label_key,
            outline_width,
            cancel_check=cancel_check,
            expected_dataset=expected_dataset,
        )
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        label_elem = sdata.labels[display_label_key]
        label_scale_levels = [
            (scale_name, level_data)
            for scale_name, level_data in self._raster_scale_levels(label_elem)
            if len(getattr(level_data, "shape", ())) == 2
        ]

        if len(label_scale_levels) == 0:
            raise ValueError(f"Expected 2D cached outlines for {display_label_key}, found no readable 2D levels")

        data = label_scale_levels[0][1]
        if len(getattr(data, "shape", ())) != 2:
            raise ValueError(f"Expected 2D cached outlines for {display_label_key}, got shape {getattr(data, 'shape', None)}")

        napari_affine = self._label_display_affine(label_elem)
        outline_levels = [level_data for _scale_name, level_data in label_scale_levels]
        outline_data = outline_levels if len(outline_levels) > 1 else outline_levels[0]
        return {
            "display_label_key": display_label_key,
            "napari_affine": napari_affine,
            "outline_data": outline_data,
            "n_levels": len(outline_levels),
            "outline_width": outline_width,
            "contrast_limits": (0.0, float(OUTLINE_COVERAGE_MAX)),
            "base_shape": tuple(int(x) for x in data.shape),
            "base_dtype": getattr(data, "dtype", "unknown"),
        }

    def _finish_label_layer(self, ds: str, label_key: str, prepared: dict[str, object] | None) -> int:
        """Add the prepared label outline layer to the viewer (GUI thread only)."""
        if prepared is None:
            return 0
        n_levels = int(prepared["n_levels"])
        layer_name = make_layer_name(ds, "labels", label_key)
        self._remove_layer_by_name(layer_name)
        layer_color = np.asarray(segmentation_color(label_key), dtype=np.float32)
        color_map = outline_coverage_colormap(
            f"{label_key}_outline",
            layer_color,
            alpha=float(self.args.shape_opacity),
        )

        seg_layer = self.viewer.add_image(
            prepared["outline_data"],
            name=layer_name,
            affine=prepared["napari_affine"],
            colormap=color_map,
            contrast_limits=tuple(
                prepared.get("contrast_limits", (0.0, float(OUTLINE_COVERAGE_MAX)))
            ),
            cache=NAPARI_DASK_CACHE_ENABLED,
            interpolation2d=str(getattr(self.args, "label_interpolation", "nearest")),
            multiscale=n_levels > 1,
            opacity=self.args.shape_opacity,
            blending="additive",
            visible=not self.args.hide_shapes,
        )
        # Hiding the ProSeg (cell-inspector) layer disables cell picking and drops
        # any current highlights; showing it re-enables clicking.
        try:
            seg_layer.events.visible.connect(self._on_segmentation_visibility_changed)
        except Exception:
            pass
        # Apply the configured fixed interpolation to a freshly created layer.
        self._apply_label_zoom_interpolation()
        log.info(
            "[%s] Added label outline layer %s from cache=%s shape=%s dtype=%s levels=%s width=%s source=cache",
            ds,
            label_key,
            prepared["display_label_key"],
            prepared["base_shape"],
            prepared["base_dtype"],
            n_levels,
            prepared["outline_width"],
        )
        return 1

    def _resolve_points_columns(self):
        if self._active_sdata is None or self.active_dataset is None:
            raise RuntimeError("No active dataset.")
        if len(self._active_sdata.points) == 0:
            raise RuntimeError("No points available in SpatialData.")

        ds = str(self.active_dataset).upper()
        metadata = self._transcript_source_metadata(ds)
        points_key = (str(metadata["points"]) if metadata is not None else
                      "transcripts" if "transcripts" in self._active_sdata.points else
                      next((str(key) for key in self._active_sdata.points
                            if not str(key).startswith("transcripts_pciseq_")), ""))
        if self._transcript_source_key(ds) != "native" and metadata is None:
            raise KeyError(f"Selected transcript assignment source is unavailable for {ds}")
        spec = self._dataset_platform_spec(ds)
        return self._resolve_points_columns_for(
            self._active_sdata,
            points_key,
            instance_key_fallback=bool(spec is not None and spec.assignment_instance_key_fallback),
        )

    @staticmethod
    def _resolve_points_columns_for(sdata_obj, points_key: str, *, instance_key_fallback: bool = False):
        """Resolve columns from one exact points element rather than collection order.

        ``original_assignment`` (the vendor instance key) stands in for a missing
        assignment column only when ``instance_key_fallback`` is set, i.e. for a
        platform whose spec opts in (Atera).  Canonical MerXen Xenium/MERSCOPE
        points that carry only ``original_assignment`` keep ``assignment_col``
        ``None``, so their cell index and transcript-cache identity are unchanged.
        """
        if points_key not in getattr(sdata_obj, "points", {}):
            raise KeyError(f"points[{points_key}] is missing")
        points_obj = sdata_obj.points[points_key]
        x_col = first_existing_col(points_obj, ["x", "x_micron", "global_x", "x_location", "observed_x"])
        y_col = first_existing_col(points_obj, ["y", "y_micron", "global_y", "y_location", "observed_y"])
        assignment_col = first_existing_col(points_obj, ["assignment", "cell", "cell_id"])
        if assignment_col is None and instance_key_fallback:
            assignment_col = first_existing_col(points_obj, ["original_assignment"])

        if x_col is None or y_col is None:
            raise KeyError(f"Could not resolve x/y columns in points[{points_key}]")
        return points_key, points_obj, x_col, y_col, assignment_col

    def load_selected_labels(self, dataset_name: str, shape_keys: list[str]):
        if self._paired_session is not None:
            keys = [str(key) for key in shape_keys]
            added = self._load_paired_segmentations(keys)
            self._set_status(
                f"Paired view loaded {added} precomputed segmentation layer(s)."
            )
            return added
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return

        ds = self.active_dataset
        keys = [str(k) for k in shape_keys]
        if not keys:
            self._set_status("No segmentation selected.")
            return

        # A dataset session retains display-ready outline specs. Switching away
        # and back can therefore restore previously prepared masks immediately,
        # without reopening zarr or rebuilding their pyramids.
        session = self._dataset_sessions.get(str(ds))
        cached_specs: list[dict[str, object]] = []
        if session is not None:
            for key in keys:
                label_key = self._label_key_for_shape_key(key)
                spec = session.label_specs.get(label_key)
                if spec is None:
                    cached_specs = []
                    break
                cached_specs.append(dict(spec))
        if cached_specs:
            self._label_build_generation += 1
            generation = self._label_build_generation
            mem_before = memory_snapshot_gb()
            self._begin_progress("masks", f"{ds}: restoring prepared cell segmentation…")
            self._apply_label_build(
                generation,
                str(ds),
                mem_before,
                {
                    "specs": cached_specs,
                    "total_labels": sum(int(spec.get("n_labels", 1)) for spec in cached_specs),
                    "build_seconds": 0.0,
                },
            )
            return

        task_key = (
            str(ds),
            tuple(sorted(keys)),
            int(getattr(self.args, "label_contour_width", 1)),
        )
        cancel_token = self._begin_task_token("masks", task_key)
        if cancel_token is None:
            self._set_status(f"{ds}: that segmentation load is already running.")
            return
        self._label_build_generation += 1
        generation = self._label_build_generation
        mem_before = memory_snapshot_gb()
        self._begin_progress(
            "masks",
            f"{ds}: loading/computing cell segmentation ({', '.join(keys)})...",
        )

        def compute():
            # Heavy: rasterizes shapes to labels (first run) and builds the
            # outline pyramid, both with zarr I/O. Returns display-ready specs;
            # the napari layers are added on the GUI thread in the apply step.
            t0 = time.time()
            specs: list[dict[str, object]] = []
            total_labels = 0
            with self._store_io_slots:
                for key in keys:
                    self._raise_if_task_cancelled(cancel_token.is_set, ds)
                    if self._segmentation_source() == "labels" and key in self._active_sdata.labels:
                        label_key = key
                    else:
                        label_key = self.ensure_label_for_shape_key(
                            key,
                            cancel_check=cancel_token.is_set,
                            expected_dataset=ds,
                        )
                    prepared = self._prepare_label_outline_display(
                        label_key,
                        cancel_check=cancel_token.is_set,
                        expected_dataset=ds,
                    )
                    try:
                        n_labels = int(len(self._active_sdata.shapes[key]))
                    except Exception:
                        n_labels = 1
                    specs.append({"label_key": label_key, "prepared": prepared, "n_labels": n_labels})
                    total_labels += n_labels
                    if len(keys) > 1:
                        self._report_progress("masks", len(specs), len(keys), unit="segmentations")
            return {"specs": specs, "total_labels": total_labels, "build_seconds": time.time() - t0}

        if thread_worker is None:
            try:
                payload = compute()
            except Exception as exc:
                self._handle_label_build_error(
                    generation, ds, mem_before, exc, cancel_token
                )
                return
            self._apply_label_build(
                generation, ds, mem_before, payload, cancel_token
            )
            return

        worker_factory = thread_worker(compute)
        worker = worker_factory()
        worker.returned.connect(
            lambda payload, gen=generation, d=ds, mb=mem_before, token=cancel_token: self._apply_label_build(
                gen, d, mb, payload, token
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, d=ds, mb=mem_before, token=cancel_token: self._handle_label_build_error(
                gen, d, mb, exc, token
            )
        )
        self._label_build_worker = worker
        worker.start()

    def _apply_label_build(
        self,
        generation: int,
        ds: str,
        mem_before: dict[str, float],
        payload: dict[str, object],
        token: Event | None = None,
    ):
        if token is not None:
            self._finish_task_token("masks", token)
        if (
            generation != self._label_build_generation
            or self.active_dataset != ds
            or (token is not None and token.is_set())
        ):
            return
        self._label_build_worker = None
        self._end_progress("masks")
        added_layers = 0
        for spec in payload["specs"]:
            added = self._finish_label_layer(ds, str(spec["label_key"]), spec["prepared"])
            if added > 0:
                added_layers += 1
            session = self._dataset_sessions.get(ds)
            if session is not None:
                session.label_specs[str(spec["label_key"])] = dict(spec)
        self._publish_loaded_segmentation_keys()
        mem_after = memory_snapshot_gb()
        self._set_status(
            f"{ds} loaded label outline layer(s)={added_layers}, "
            f"labels={int(payload['total_labels']):,} | "
            f"RSS {mem_before['rss_gb']:.1f}->{mem_after['rss_gb']:.1f} GB "
            f"(build={float(payload.get('build_seconds', 0.0)):.1f}s)"
        )
        if added_layers:
            self._schedule_canvas_visibility_repair(ds)

    def _handle_label_build_error(
        self,
        generation: int,
        ds: str,
        mem_before: dict[str, float],
        exc,
        token: Event | None = None,
    ):
        if token is not None:
            self._finish_task_token("masks", token)
        if generation != self._label_build_generation:
            return
        self._label_build_worker = None
        self._end_progress("masks")
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        self._set_status(f"{ds} label outline build failed: {message}")
        log.error("[%s] Label outline build failed: %s", ds, message)

    def _label_pyramid_levels_from_element(self, elem) -> list[object]:
        """Return the 2D label DataArrays of a stored label element, coarsest last."""
        return [
            level_data
            for _scale_name, level_data in self._raster_scale_levels(elem)
            if len(getattr(level_data, "shape", ())) == 2
        ]

    def _ensure_label_pyramid_cache(
        self,
        label_key: str,
        step: int,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> list[object]:
        """Ensure a materialized max-pooled label pyramid exists for a single-scale
        label element, returning the coarse levels (base excluded).

        Mirrors the image pyramid cache but uses ``np.max`` coarsening so label
        ids survive downsampling — this keeps the value-overlay colouring exactly
        what the previous lazy ``lazy_label_pyramid`` produced, just persisted so
        zoomed-out views no longer re-read the full-resolution label array.
        """
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        sdata = self._active_sdata
        ds = self.active_dataset
        if sdata is None or ds is None or da is None:
            return []
        if is_derived_cache_key(label_key):
            return []

        step = max(2, int(step))
        cache_key = derived_label_pyramid_cache_key(label_key, step)
        source_cache_attrs = self._label_cache_attrs(label_key)
        expected = {
            "kind": "label_pyramid",
            "source_label_key": str(label_key),
            # A label cache format change can alter the meaning of every pixel
            # without changing its key or shape. In particular, label-cache v1
            # used positional polygon numbers while v2 uses true instance ids.
            # Tie the derived pyramid to that source format so a stale v1
            # pyramid is rebuilt along with the v2 base raster.
            "source_label_cache_version": source_cache_attrs.get("version"),
            "source_shape_key": source_cache_attrs.get("source_shape_key"),
            "downsample": int(step),
            "min_size": int(LABEL_OUTLINE_PYRAMID_MIN_SIZE),
        }
        if (
            not bool(getattr(self.args, "overwrite_derived_caches", False))
            and self._derived_cache_complete("labels", cache_key, expected, ds)
            and self._refresh_label_key_from_store(
                cache_key, dataset_name=ds, target_sdata=sdata
            )
            and self._derived_label_cache_matches_source(cache_key, label_key, sdata)
        ):
            return self._label_pyramid_levels_from_element(sdata.labels[cache_key])

        if label_key not in sdata.labels and not self._refresh_label_key_from_store(
            label_key, dataset_name=ds, target_sdata=sdata
        ):
            raise KeyError(f"Label key '{label_key}' not found in current dataset.")

        label_elem = sdata.labels[label_key]
        base_levels = self._label_pyramid_levels_from_element(label_elem)
        if len(base_levels) == 0:
            raise ValueError(f"Expected 2D labels for {label_key}, found no readable 2D levels")

        base = base_levels[0]
        levels = lazy_coarsened_pyramid(base, step=step, reducer=np.max, min_size=LABEL_OUTLINE_PYRAMID_MIN_SIZE)
        if len(levels) == 0:
            return []

        coordinate_system, transform = raster_display_transformation(label_elem)
        pyramid_tree = self._datatree_from_levels(
            levels,
            dims=("y", "x"),
            transform=transform,
            dtype=getattr(base, "dtype", None),
            coordinate_system=coordinate_system,
        )
        Labels2DModel.validate(pyramid_tree)
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        with self._cache_write_lock:
            self._raise_if_task_cancelled(cancel_check, expected_dataset)
            self._discard_derived_cache_before_write(
                "labels", cache_key, dataset_name=ds, target_sdata=sdata
            )
            sdata.labels[cache_key] = pyramid_tree
            self._set_status(
                f"{ds} writing label pyramid cache for {label_key} (downsample {step}x)..."
            )
            sdata.write_element(cache_key, overwrite=False)
            self._mark_derived_cache_complete(
                "labels",
                cache_key,
                {**expected, "levels": int(len(levels))},
                dataset_name=ds,
            )
            self._refresh_label_key_from_store(
                cache_key, dataset_name=ds, target_sdata=sdata
            )
        log.info(
            "[%s] Built label pyramid cache labels[%s] from labels[%s] downsample=%sx levels=%s",
            ds,
            cache_key,
            label_key,
            step,
            len(levels),
        )
        return self._label_pyramid_levels_from_element(sdata.labels[cache_key])

    def _build_cellpose_label_display(
        self,
        label_key: str,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> tuple[list[object], np.ndarray]:
        """Return (label_levels, napari_affine) for the cell-value overlay.

        Uses the stored pyramid when present, otherwise the lazy base plus a
        materialized max-pooled coarse pyramid, so pan/zoom over the value
        overlay reads small tiles instead of the full-resolution label array.
        """
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        sdata = self._active_sdata
        ds = self.active_dataset
        if sdata is None or ds is None:
            raise RuntimeError("No active dataset.")
        if label_key not in sdata.labels and not self._refresh_label_key_from_store(
            label_key, dataset_name=ds, target_sdata=sdata
        ):
            raise KeyError(f"Label key '{label_key}' not found in current dataset.")
        label_elem = sdata.labels[label_key]
        stored = self._label_pyramid_levels_from_element(label_elem)
        if len(stored) == 0:
            raise ValueError(f"labels[{label_key}] has no readable 2D levels")

        levels = stored
        if len(stored) == 1 and da is not None:
            step = max(2, int(self.args.image_pyramid_downsample))
            try:
                coarse = self._ensure_label_pyramid_cache(
                    label_key,
                    step,
                    cancel_check=cancel_check,
                    expected_dataset=expected_dataset,
                )
            except Exception as exc:
                self._raise_if_task_cancelled(cancel_check, expected_dataset)
                log.warning(
                    "[%s] Label pyramid cache build failed for %s (%s); using lazy fallback.",
                    ds,
                    label_key,
                    exc,
                )
                coarse = lazy_label_pyramid(stored[0])[1:]
            # `coarse` must be strictly smaller than the base: a stale/foreign
            # cache may still include the full-res base as its finest level, and
            # prepending stored[0] on top of that yields a non-decreasing pyramid
            # napari rejects. Drop any level not smaller than the base.
            base_shape = tuple(int(s) for s in getattr(stored[0], "shape", ()))
            coarse = [
                level
                for level in coarse
                if tuple(int(s) for s in getattr(level, "shape", ())) < base_shape
            ]
            if coarse:
                levels = [stored[0]] + list(coarse)
        return levels, self._label_display_affine(label_elem)

    def _ensure_cellpose_label_key(
        self,
        *,
        quantification: MaskQuantification | None = None,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> str:
        """Return the label element the per-cell statistics colour.

        ``quantification`` defaults to the MOSAIK Cellpose table. A MerXen
        vendor-label alias (Atera) is used as stored; it is never rebuilt.
        """
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        if self._active_sdata is None or self.active_dataset is None:
            raise RuntimeError("No active dataset.")
        if quantification is None:
            quantification = discover_mask_quantification(
                getattr(self.datasets.get(self.active_dataset), "zarr_path", None)
            ) or MaskQuantification(
                CELLPOSE_QUANTIFICATION_TABLE_KEY, CELLPOSE_SHAPE_KEY, CELLPOSE_LABEL_KEY
            )
        shape_key = quantification.shape_key
        label_key = quantification.label_key

        if shape_key not in self._active_sdata.shapes:
            shapes_sdata = self._read_shapes_from_store()
            if shapes_sdata is not None:
                for key, value in shapes_sdata.shapes.items():
                    self._active_sdata.shapes[key] = value

        vendor = self._vendor_label_marker(label_key)
        if vendor is not None:
            return self._resolve_vendor_label_alias(label_key, shape_key, vendor)

        # This ``*_labels`` name is viewer-generated, so require its cache
        # marker. Markerless legacy caches may still use positional id+1.
        if (
            not self.args.overwrite_labels
            and (
                label_key in self._active_sdata.labels
                or self._refresh_label_key_from_store(label_key)
            )
        ):
            if self._label_cache_is_complete(label_key, shape_key):
                return label_key

        return self.ensure_label_for_shape_key(
            shape_key,
            cancel_check=cancel_check,
            expected_dataset=expected_dataset,
        )

    def _compute_cellpose_value_payload(
        self,
        zarr_path: Path,
        channel: str,
        statistic: str,
        colormap_name: str,
        table_key: str | None = None,
    ) -> dict[str, object]:
        quantification = load_cellpose_quantification_values(
            zarr_path,
            channel=channel,
            statistic=statistic,
            table_key=table_key,
        )
        colors_rgba = ensure_colormap(colormap_name).map(
            np.linspace(0.0, 1.0, CELLPOSE_VALUE_BINS, dtype=np.float32)
        )
        mapping = build_binned_label_color_dict(
            quantification.label_ids,
            quantification.values,
            colors_rgba,
        )
        return {
            "channel": str(channel),
            "statistic": str(statistic),
            "colormap_name": str(colormap_name),
            "feature": quantification.feature,
            "mapping": mapping,
            "colormap": DirectLabelColormap(color_dict=mapping.color_dict),
        }

    def _apply_cellpose_value_payload(
        self,
        generation: int,
        payload: dict[str, object],
        token: Event | None = None,
    ):
        if token is not None:
            self._finish_task_token("cell-values", token)
        if (
            generation != self._cellpose_value_generation
            or self.active_dataset != payload.get("dataset")
            or (token is not None and token.is_set())
        ):
            return
        self._cellpose_value_worker = None
        if self._active_sdata is None:
            return

        label_key = str(payload["label_key"])
        label_levels = payload["label_levels"]
        napari_affine = payload["napari_affine"]
        if not label_levels:
            self._set_status(f"{self.active_dataset} Cellpose value overlay failed: labels[{label_key}] has no 2D levels.")
            return
        label_data = label_levels if len(label_levels) > 1 else label_levels[0]

        ds = self.active_dataset
        channel = str(payload["channel"])
        statistic = str(payload["statistic"])
        shape_key = str(payload.get("shape_key") or CELLPOSE_SHAPE_KEY)
        layer_name = make_layer_name(ds, "cell_values", shape_key, f"{channel} {statistic}")
        self._remove_layers_by_prefix(layer_name_prefix(ds, "cell_values"))
        self.viewer.add_labels(
            label_data,
            name=layer_name,
            affine=napari_affine,
            cache=NAPARI_DASK_CACHE_ENABLED,
            colormap=payload["colormap"],
            multiscale=len(label_levels) > 1,
            opacity=min(1.0, max(0.0, float(self.args.shape_opacity))),
            blending="translucent",
            visible=True,
        )

        mapping = payload["mapping"]
        source_name = str(payload.get("source_name") or "Cellpose")
        self._set_status(
            f"{ds} {source_name} values: {channel} {statistic} ({payload['colormap_name']}), "
            f"{mapping.lower_percentile:g}-{mapping.upper_percentile:g}%="
            f"{mapping.clip_low:.4g}..{mapping.clip_high:.4g}; "
            f"finite={mapping.finite_count:,}/{mapping.label_count:,}, "
            f"colors={mapping.unique_color_count:,}."
        )
        log.info(
            "[%s] Added Cellpose value overlay label=%s channel=%s statistic=%s colormap=%s "
            "clip=(%s, %s) finite=%s/%s colors=%s levels=%s",
            ds,
            label_key,
            channel,
            statistic,
            payload["colormap_name"],
            mapping.clip_low,
            mapping.clip_high,
            mapping.finite_count,
            mapping.label_count,
            mapping.unique_color_count,
            len(label_levels),
        )

    def _handle_cellpose_value_error(
        self, generation: int, exc, token: Event | None = None
    ):
        if token is not None:
            self._finish_task_token("cell-values", token)
        if generation != self._cellpose_value_generation:
            return
        self._cellpose_value_worker = None
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        self._set_status(f"{self.active_dataset} Cellpose value overlay failed: {message}")
        log.error("[%s] Cellpose value overlay failed: %s", self.active_dataset, message)

    def load_cellpose_value_overlay(
        self,
        dataset_name: str,
        channel: str,
        statistic: str,
        colormap_name: str,
    ):
        if self._paired_session is not None:
            self._set_status(
                "Per-cell statistic overlays are unavailable in paired mode."
            )
            return False
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return
        cfg = self.datasets[self.active_dataset]
        quantification = self._dataset_quantification(self.active_dataset)
        if quantification is None:
            self._set_status(f"Missing {CELLPOSE_QUANTIFICATION_TABLE_KEY}; cannot load Cellpose value overlay.")
            return

        ds = self.active_dataset
        task_key = (
            ds,
            str(channel),
            str(statistic),
            str(colormap_name),
        )
        cancel_token = self._begin_task_token("cell-values", task_key)
        if cancel_token is None:
            self._set_status("That Cellpose value overlay is already being prepared.")
            return
        self._cellpose_value_generation += 1
        generation = self._cellpose_value_generation
        self._set_status(f"{ds} building Cellpose value overlay: {channel} {statistic}...")
        self._sync_umap_from_statistic(channel, statistic, colormap_name)

        def compute():
            # Heavy: prepares (rasterizes if needed) the Cellpose labels, builds
            # the color mapping, and materializes a max-pooled label pyramid so
            # the overlay pans/zooms without re-reading the full-resolution
            # labels. All off the GUI thread; layer creation happens on apply.
            with self._store_io_slots:
                self._raise_if_task_cancelled(cancel_token.is_set, ds)
                label_key = self._ensure_cellpose_label_key(
                    quantification=quantification,
                    cancel_check=cancel_token.is_set,
                    expected_dataset=ds,
                )
                label_levels, napari_affine = self._build_cellpose_label_display(
                    label_key,
                    cancel_check=cancel_token.is_set,
                    expected_dataset=ds,
                )
                self._raise_if_task_cancelled(cancel_token.is_set, ds)
                payload = self._compute_cellpose_value_payload(
                    cfg.zarr_path, channel, statistic, colormap_name,
                    table_key=quantification.table_key,
                )
            return {
                **payload,
                "dataset": ds,
                "shape_key": quantification.shape_key,
                "source_name": quantification.display_name,
                "label_key": label_key,
                "label_levels": label_levels,
                "napari_affine": napari_affine,
            }

        if thread_worker is None:
            try:
                payload = compute()
            except Exception as exc:
                self._handle_cellpose_value_error(generation, exc, cancel_token)
                return
            self._apply_cellpose_value_payload(generation, payload, cancel_token)
            return

        worker_factory = thread_worker(compute)
        worker = worker_factory()
        worker.returned.connect(
            lambda payload, gen=generation, token=cancel_token: self._apply_cellpose_value_payload(
                gen, payload, token
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, token=cancel_token: self._handle_cellpose_value_error(
                gen, exc, token
            )
        )
        self._cellpose_value_worker = worker
        worker.start()

    def remove_cellpose_value_overlay(self, dataset_name: str):
        ds = str(dataset_name).upper()
        token = self._task_cancel_events.get("cell-values")
        if token is not None:
            token.set()
            self._finish_task_token("cell-values", token)
        self._cellpose_value_generation += 1
        self._cellpose_value_worker = None
        removed = 0
        prefix = layer_name_prefix(ds, "cell_values")
        names = [str(layer.name) for layer in self.viewer.layers]
        for layer_name in matching_layer_names(names, prefix):
            before = len(self.viewer.layers)
            self._remove_layer_by_name(layer_name)
            if len(self.viewer.layers) < before:
                removed += 1
        self._set_status(f"{ds} removed {removed} Cellpose value overlay layer(s).")

    def unload_selected_shapes(self, dataset_name: str, shape_keys: list[str]):
        if self._paired_session is not None and self._paired_registry is not None:
            removed = 0
            for logical_key in dict.fromkeys(str(key) for key in shape_keys):
                removed += len(
                    self._remove_paired_slot(
                        LayerSlotKey("segmentation", logical_key)
                    )
                )
                self._paired_session.loaded_segmentations.discard(logical_key)
            self._publish_loaded_segmentation_keys()
            self._set_status(
                f"Paired view removed {removed} segmentation layer(s)."
            )
            return removed
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return
        ds = str(dataset_name).upper()
        removed = 0
        for shape_key in shape_keys:
            layer_names = [
                make_layer_name(ds, self._segmentation_layer_type(), shape_key),
                make_layer_name(ds, "labels", shape_key),
                make_layer_name(ds, "labels", self._label_key_for_shape_key(shape_key)),
            ]
            for name in layer_names:
                before = len(self.viewer.layers)
                self._remove_layer_by_name(name)
                if len(self.viewer.layers) < before:
                    removed += 1
        self._publish_loaded_segmentation_keys()
        self._set_status(f"{ds} removed {removed} {self._segmentation_layer_type()} layer(s).")

    # ------------------------------------------------------------------
    # Per-gene transcript renderer
    # ------------------------------------------------------------------
    def _gene_layer_name(self, ds: str, symbol: str) -> str:
        return f"Genes | {gene_marker_symbol_label(symbol)}"

    def _gene_max_render_points(self) -> int:
        """The Xenium/MERSCOPE render cap (``--gene-max-render-points``; unset = default).

        ATERA reads the flag itself: unset there means the AUTO budget.
        """
        value = getattr(self.args, "gene_max_render_points", None)
        return int(DEFAULT_GENE_MAX_RENDER_POINTS if value is None else value)

    def _transcript_source_key(self, dataset: str) -> str:
        return getattr(self, "_transcript_assignment_sources", {}).get(
            str(dataset).upper(), "native"
        )

    def _transcript_source_metadata(self, dataset: str, source: str | None = None):
        key = self._transcript_source_key(dataset) if source is None else str(source)
        if key == "native":
            return None
        cfg = getattr(self, "datasets", {}).get(str(dataset).upper())
        path = getattr(cfg, "zarr_path", None)
        metadata = assignment_source_points(path, key) if path is not None else None
        return metadata

    def _transcript_source_identity(self, dataset: str) -> tuple[str, str]:
        key = self._transcript_source_key(dataset)
        metadata = self._transcript_source_metadata(dataset)
        return key, str(metadata.get("analysis_id", "")) if metadata else ""

    def _transcript_payload_is_current(self, dataset: str, payload: dict) -> bool:
        return (
            str(payload.get("assignment_source", "native")),
            str(payload.get("analysis_id", "")),
        ) == self._transcript_source_identity(dataset)

    def _publish_transcript_sources(self, state: GeneInspectorState | None = None):
        widget = self._gene_inspector_widget
        if widget is None or not hasattr(widget, "set_assignment_sources"):
            return
        paired = self._paired_session is not None
        platforms = ("MERSCOPE", "XENIUM") if paired else (self.active_dataset,)
        platforms = tuple(ds for ds in platforms if ds is not None)
        options = {"native": "Native assignments"}
        for source in CELL_TYPE_SOURCES:
            if getattr(source, "method", "") != "pciseq":
                continue
            available = [
                ds
                for ds in platforms
                if self._transcript_source_metadata(ds, source.key)
            ]
            if available:
                suffix = (
                    f" ({', '.join(available)} only)"
                    if len(available) != len(platforms)
                    else ""
                )
                options[source.key] = source.label + suffix
        selected = self._transcript_source_key(platforms[0]) if platforms else "native"
        summary = ""
        if selected != "native":
            if selected not in options:
                source = cell_type_source(selected)
                options[selected] = (
                    f"{source.label if source else selected} (unavailable)"
                )
            missing = [
                ds for ds in platforms if self._transcript_source_metadata(ds) is None
            ]
            if missing:
                summary = f"Unavailable for {', '.join(missing)}; those transcripts and cell assignments are hidden."
            states = (
                getattr(self, "_gene_inspector_states", {}).values()
                if paired
                else (state,)
            )
            counts: dict[str, int] = {}
            for item in states:
                if (
                    item is not None
                    and getattr(item, "assignment_source", "native") == selected
                ):
                    for status, count in (
                        getattr(item.store, "source_status_counts", None) or {}
                    ).items():
                        counts[status] = counts.get(status, 0) + int(count)
            if counts:
                summary += (" " if summary else "") + "; ".join(
                    f"{counts.get(key, 0):,} {label}"
                    for key, label in (
                        ("assigned", "assigned"),
                        ("background", "modelled background"),
                        ("not_modelled", "not modelled"),
                    )
                )
        widget.set_assignment_sources(
            options,
            selected,
            summary,
            dataset="PAIRED" if paired else self.active_dataset,
        )

    def set_transcript_assignment_source(self, dataset_name: str, source_key: str):
        source_key = str(source_key)
        paired = self._paired_session is not None
        platforms = ("MERSCOPE", "XENIUM") if paired else (str(dataset_name).upper(),)
        if source_key != "native" and not any(
            self._transcript_source_metadata(ds, source_key) is not None
            for ds in platforms
        ):
            self._set_status(
                f"Transcript assignment source {source_key} is unavailable."
            )
            return False
        if not hasattr(self, "_transcript_assignment_sources"):
            self._transcript_assignment_sources = {}
        for ds in platforms:
            self._transcript_assignment_sources[ds] = source_key
            session = self._dataset_sessions.get(ds)
            if session is not None:
                session.gene_payload = None
        if paired:
            self._teardown_paired_gene_inspector(clear_widget=False)
            self._clear_paired_cell_selections()
        else:
            self._teardown_gene_inspector(platforms[0])
        self._publish_transcript_sources()
        self.open_gene_inspector("PAIRED" if paired else platforms[0])
        return True

    def _resolve_gene_points_columns(self):
        points_key, points_obj, x_col, y_col, assignment_col = self._resolve_points_columns()
        gene_col = resolve_gene_column(points_obj)
        background_col = first_existing_col(points_obj, ["background"])
        metadata = self._transcript_source_metadata(self.active_dataset)
        if metadata:
            assignment_col = str(metadata["assignment_column"])
            background_col = str(metadata["background_column"])
        return points_key, points_obj, x_col, y_col, assignment_col, gene_col, background_col

    def _paired_gene_build_input(self, platform: str):
        session = self._paired_session
        if session is None:
            raise RuntimeError("No paired dataset is loaded.")
        metadata = self._transcript_source_metadata(platform)
        if self._transcript_source_key(platform) != "native" and metadata is None:
            raise KeyError(f"Selected transcript assignment source is unavailable for {platform}")
        points_key = str(metadata["points"]) if metadata else session.contract.profile(platform).points_key
        points_key, points_obj, x_col, y_col, assignment_col = (
            self._resolve_points_columns_for(session.sdata[platform], points_key)
        )
        gene_col = resolve_gene_column(points_obj)
        if gene_col is None:
            raise KeyError(f"{platform} points[{points_key}] has no gene column")
        background_col = first_existing_col(points_obj, ["background"])
        if metadata:
            assignment_col = str(metadata["assignment_column"])
            background_col = str(metadata["background_column"])
        return (
            points_key,
            points_obj,
            x_col,
            y_col,
            assignment_col,
            gene_col,
            background_col,
        )

    def _paired_assignment_display_input(self, platform: str, metadata: dict | None):
        session = self._paired_session
        if session is None or metadata is None:
            return None
        display_key = session.contract.profile(platform).points_key
        if str(metadata["source_points"]) == str(display_key):
            return None
        key, points, x_col, y_col, _assignment = self._resolve_points_columns_for(
            session.sdata[platform], display_key
        )
        gene_col = resolve_gene_column(points)
        if gene_col is None:
            raise KeyError(f"{platform} aligned points[{key}] has no gene column")
        if "transcript_id" not in points.columns:
            raise KeyError(
                f"{platform} aligned points[{key}] has no exact transcript_id for pciSeq assignments"
            )
        return key, points, x_col, y_col, gene_col

    @staticmethod
    @contextmanager
    def _assignment_display_spool(points):
        """Reuse one bounded exact-ID join across both transcript passes."""
        if isinstance(points, pd.DataFrame):
            yield points
            return
        import dask.dataframe as dd

        categorical = {column: "string" for column, dtype in points.dtypes.items()
                       if isinstance(dtype, pd.CategoricalDtype)}
        if categorical:
            points = points.astype(categorical)

        # A lazy shuffled graph would otherwise be recomputed for each output
        # partition in each streaming pass. Spool its narrow columns once,
        # outside the sample, without retaining all transcripts in memory.
        with TemporaryDirectory(prefix="napari-assignment-display-") as scratch:
            parquet = Path(scratch) / "points"
            with dask.config.set({"temporary-directory": scratch}):
                points.to_parquet(
                    str(parquet),
                    write_index=False,
                    compute_kwargs={"scheduler": "synchronous"},
                )
            yield dd.read_parquet(str(parquet))

    def _open_paired_gene_inspector(self):
        session = self._paired_session
        if session is None:
            return False
        self._teardown_paired_gene_inspector(clear_widget=False)
        self._publish_transcript_sources()
        identities = {ds: self._transcript_source_identity(ds) for ds in ("MERSCOPE", "XENIUM")}
        metadata = {ds: self._transcript_source_metadata(ds) for ds in identities}
        try:
            inputs = {ds: self._paired_gene_build_input(ds) for ds in identities
                      if identities[ds][0] == "native" or metadata[ds] is not None}
            display_inputs = {ds: self._paired_assignment_display_input(ds, metadata[ds]) for ds in inputs}
        except (KeyError, ValueError) as exc:
            self._set_status(f"Paired transcript load failed: {exc}")
            return False
        self._gene_build_generation += 1
        generation = self._gene_build_generation
        task_key = (
            "PAIRED",
            session.contract.pair_id,
            tuple((ds, *identity) for ds, identity in identities.items()),
            tuple((ds, value[0] if value else None) for ds, value in display_inputs.items()),
            self._gene_max_render_points(),
            int(getattr(self.args, "random_state", 42)),
        )
        cancel_token = self._begin_task_token("transcripts", task_key)
        if cancel_token is None:
            self._set_status("Paired transcript loading is already running.")
            return True
        self._begin_progress(
            "transcripts", "Loading aligned transcripts for both datasets…"
        )
        max_points = self._gene_max_render_points()
        random_state = int(getattr(self.args, "random_state", 42))
        pair_id = session.contract.pair_id
        cell_index_wanted = {
            platform: self._eager_cell_index_wanted(platform, entry[4])
            for platform, entry in inputs.items()
        }

        def compute():
            payloads: dict[str, dict] = {}
            with self._store_io_slots:
                for offset, platform in enumerate(("MERSCOPE", "XENIUM")):
                    if cancel_token.is_set():
                        raise RuntimeError("Paired transcript build cancelled")
                    if platform not in inputs:
                        continue
                    (
                        points_key,
                        points_obj,
                        x_col,
                        y_col,
                        assignment_col,
                        gene_col,
                        background_col,
                    ) = inputs[platform]
                    source_key, analysis_id = identities[platform]
                    status_col = (metadata[platform] or {}).get("status_column")
                    display = display_inputs[platform]
                    assignment_gene_col = gene_col
                    if display is not None:
                        display_points_key, display_points, x_col, y_col, gene_col = display
                    else:
                        display_points_key = None
                    resolution = None

                    def resolve_reference(genes, ds=platform):
                        nonlocal resolution
                        resolution = resolve_cell_type_marker_reference(
                            session.configs[ds].zarr_path, genes
                        )
                        return resolution.reference

                    started = time.time()
                    seed = random_state + offset
                    cache_request = make_transcript_cache_request(
                        zarr_path=session.configs[platform].zarr_path,
                        points_key=points_key,
                        x_col=x_col,
                        y_col=y_col,
                        gene_col=gene_col,
                        assignment_col=assignment_col,
                        background_col=background_col,
                        max_points=max_points if max_points > 0 else None,
                        random_state=seed,
                        build_cell_index=cell_index_wanted[platform],
                        assignment_source=source_key,
                        analysis_id=analysis_id,
                        status_col=status_col,
                        coordinate_points_key=display_points_key,
                    )
                    payload = (
                        load_transcript_payload(
                            cache_request,
                            cancel_check=cancel_token.is_set,
                        )
                        if cache_request is not None
                        else None
                    )
                    if payload is None:
                        if display is not None:
                            # Join only after a cache miss, on the background
                            # worker. Row order and image affines are never used
                            # to transfer assignments to registered coordinates.
                            points_obj = assignment_points_in_display_frame(
                                points_obj, display_points,
                                assignment_gene_col=assignment_gene_col,
                                display_gene_col=gene_col,
                                assignment_col=assignment_col,
                                background_col=background_col,
                                status_col=status_col,
                                coordinate_cols=(x_col, y_col),
                            )
                        spool = self._assignment_display_spool(points_obj) if display is not None else nullcontext(points_obj)
                        with spool as render_points:
                            if cancel_token.is_set():
                                raise RuntimeError("Paired transcript build cancelled")
                            store = build_gene_point_groups(
                                render_points,
                                x_col=x_col,
                                y_col=y_col,
                                gene_col=gene_col,
                                assignment_col=assignment_col,
                                background_col=background_col,
                                reference_resolver=resolve_reference,
                                max_points=max_points if max_points > 0 else None,
                                random_state=seed,
                                build_cell_index=cell_index_wanted[platform],
                                cancel_check=cancel_token.is_set,
                                status_col=status_col,
                                progress=lambda done, n, p=platform, i=offset: self._report_progress(
                                    "transcripts", done, n,
                                    text=f"{p}: streaming transcripts ({i + 1} of 2)", unit="partition reads",
                                ),
                            )
                        payload = {
                            "points_key": points_key,
                            "store": store,
                            "reference": (
                                None
                                if resolution is None
                                else resolution.reference
                            ),
                            "reference_resolution": resolution,
                            "cache_hit": False,
                        }
                        if not cancel_token.is_set() and cache_request is not None:
                            payload["cache_saved"] = save_transcript_payload(
                                cache_request,
                                payload,
                                cancel_check=cancel_token.is_set,
                            )
                    payload["build_seconds"] = time.time() - started
                    payload["assignment_source"] = source_key
                    payload["analysis_id"] = analysis_id
                    payload["paired_source_identities"] = identities
                    payload["display_points_key"] = display_points_key
                    payloads[platform] = payload
            return pair_id, payloads

        if thread_worker is None:
            try:
                result_pair_id, payloads = compute()
            except Exception as exc:
                self._handle_paired_gene_build_error(
                    generation, exc, cancel_token
                )
                return False
            self._apply_paired_gene_build(
                generation, result_pair_id, payloads, cancel_token
            )
            return True
        worker = thread_worker(compute)()
        worker.returned.connect(
            lambda result, gen=generation, token=cancel_token: self._apply_paired_gene_build(
                gen, result[0], result[1], token
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, token=cancel_token: self._handle_paired_gene_build_error(
                gen, exc, token
            )
        )
        self._gene_build_worker = worker
        worker.start()
        return True

    def _new_gene_inspector_state(
        self, platform: str, payload: dict
    ) -> GeneInspectorState:
        store = payload["store"]
        reference = payload.get("reference")
        resolution = payload.get("reference_resolution")
        coarse_scheme = build_cell_type_gene_visuals(
            store.genes, reference, kind="coarse"
        )
        fine_scheme = build_cell_type_gene_visuals(
            store.genes, reference, kind="fine"
        )
        broad_available = bool(
            reference and any(bool(info.get("broad")) for info in reference.values())
        )
        fine_available = bool(
            reference and any(bool(info.get("fine")) for info in reference.values())
        )
        ordering = (
            "coarse"
            if broad_available
            else "fine" if fine_available else "alphabetical"
        )
        show_controls = bool(getattr(self.args, "gene_show_controls", False))
        # Provisional per-platform mode; ``_harmonize_paired_gene_states``
        # settles the final mode over the union panel.
        panel_mode = gene_panel_mode_for(platform, len(store.genes))
        if panel_mode == GENE_PANEL_MODE_SELECTION:
            enabled: set[str] = set()
        else:
            enabled = {
                gene
                for gene in store.genes
                if show_controls or gene not in store.control_genes
            }
        timer = QTimer()
        timer.setSingleShot(True)
        state = GeneInspectorState(
            dataset=platform,
            points_key=str(payload["points_key"]),
            assignment_source=str(payload.get("assignment_source", "native")),
            analysis_id=str(payload.get("analysis_id", "")),
            store=store,
            gene_visuals=store.gene_visuals or coarse_scheme.visuals,
            layer_names=[],
            enabled_genes=enabled,
            spot_size=float(
                getattr(self.args, "gene_spot_size", DEFAULT_GENE_SPOT_SIZE)
            ),
            hide_assigned=bool(getattr(self.args, "gene_hide_assigned", False)),
            hide_background=bool(
                getattr(self.args, "gene_hide_background", False)
            ),
            show_controls=show_controls,
            rebuild_timer=timer,
            pending_groups=set(),
            highlighted_genes=[],
            group_display_ranges=[[] for _ in store.group_symbols],
            group_shown_masks=[
                np.zeros(len(coords), dtype=bool) for coords in store.group_coords
            ],
            reference=reference,
            reference_source=getattr(resolution, "source", ""),
            reference_summary=getattr(
                resolution,
                "summary",
                "No cell-type marker reference matched this gene panel.",
            ),
            broad_ordering_available=broad_available,
            fine_ordering_available=fine_available,
            coarse_scheme=coarse_scheme,
            fine_scheme=fine_scheme,
            ordering=ordering,
            color_kind="coarse",
            colour_by_assignment=False,
            panel_mode=panel_mode,
            slot_allocator=(
                GeneSlotAllocator(GENE_SELECTION_SLOT_CAP)
                if panel_mode == GENE_PANEL_MODE_SELECTION
                else None
            ),
        )
        timer.timeout.connect(lambda ds=platform: self._flush_gene_group_rebuild(ds))
        return state

    @staticmethod
    def _regroup_gene_store_for_visuals(store, gene_visuals: dict[str, GeneVisual]) -> None:
        """Regroup one prepared point store for a shared paired visual scheme.

        ``build_gene_point_groups`` groups coordinates by marker symbol, so merely
        recolouring is insufficient when the union panel changes a gene's symbol.
        This rearranges the already-materialized render arrays in memory; it never
        rereads the SpatialData points table.
        """
        symbols_unchanged = all(
            gene in gene_visuals
            and str(gene_visuals[gene].symbol) == str(store.gene_symbol(gene))
            for gene in store.gene_offsets
        )
        if symbols_unchanged:
            # Identical (or symbol-compatible) panels are the common case.  Keep
            # the existing coordinate/color arrays and recolour them in place so
            # harmonisation does not transiently duplicate a multi-million-point
            # render store.
            store.recolor(gene_visuals)
            return

        genes_by_symbol: dict[str, list[str]] = {}
        for gene in store.gene_offsets:
            visual = gene_visuals.get(str(gene))
            symbol = getattr(visual, "symbol", None)
            if symbol is None:
                symbol = store.gene_symbol(str(gene)) or "disc"
            genes_by_symbol.setdefault(str(symbol), []).append(str(gene))

        known_symbols = [
            symbol for symbol in GENE_MARKER_SYMBOLS if symbol in genes_by_symbol
        ]
        extra_symbols = sorted(set(genes_by_symbol) - set(known_symbols))
        group_symbols = known_symbols + extra_symbols
        group_coords: list[np.ndarray] = []
        group_colors: list[np.ndarray] = []
        gene_offsets: dict[str, tuple[int, int, int, int]] = {}

        for group_index, symbol in enumerate(group_symbols):
            coords_parts: list[np.ndarray] = []
            color_parts: list[np.ndarray] = []
            cursor = 0
            for gene in sorted(genes_by_symbol[symbol]):
                old_group, fg_start, fg_end, bg_end = store.gene_offsets[gene]
                coords = np.asarray(
                    store.group_coords[int(old_group)][int(fg_start):int(bg_end)]
                )
                point_count = int(len(coords))
                foreground_count = max(0, int(fg_end) - int(fg_start))
                visual = gene_visuals[gene]
                colors = np.empty((point_count, 4), dtype=np.float32)
                colors[:] = np.asarray(visual.rgba, dtype=np.float32)
                coords_parts.append(coords)
                color_parts.append(colors)
                gene_offsets[gene] = (
                    group_index,
                    cursor,
                    cursor + foreground_count,
                    cursor + point_count,
                )
                cursor += point_count
            group_coords.append(
                np.concatenate(coords_parts, axis=0)
                if coords_parts
                else np.empty((0, 2), dtype=np.float32)
            )
            group_colors.append(
                np.concatenate(color_parts, axis=0)
                if color_parts
                else np.empty((0, 4), dtype=np.float32)
            )

        store.group_symbols = group_symbols
        store.group_coords = group_coords
        store.group_colors = group_colors
        store.gene_offsets = gene_offsets
        store.gene_visuals = dict(gene_visuals)

    def _harmonize_paired_gene_states(
        self, states: list[GeneInspectorState]
    ) -> None:
        """Give both platform states one union panel and one visual vocabulary."""
        if not states:
            return
        union_genes = sorted(
            {str(gene) for state in states for gene in state.store.genes}
        )
        # Let MERSCOPE win a conflicting reference entry, while retaining
        # platform-only reference entries from Xenium.  Sort explicitly rather
        # than relying on the caller's state order: async build payloads and
        # focused callers must produce the same visual vocabulary too.
        merged_reference: dict[str, dict] = {}
        reference_priority = {"XENIUM": 0, "MERSCOPE": 1}
        for state in sorted(
            states,
            key=lambda item: (
                reference_priority.get(str(item.dataset).upper(), -1),
                str(item.dataset).upper(),
            ),
        ):
            if state.reference:
                merged_reference.update(
                    {str(gene): dict(info) for gene, info in state.reference.items()}
                )
        reference = merged_reference or None
        coarse_scheme = build_cell_type_gene_visuals(
            union_genes, reference, kind="coarse"
        )
        fine_scheme = build_cell_type_gene_visuals(
            union_genes, reference, kind="fine"
        )
        broad_available = bool(
            reference
            and any(bool(info.get("broad")) for info in reference.values())
        )
        fine_available = bool(
            reference
            and any(bool(info.get("fine")) for info in reference.values())
        )
        ordering = (
            "coarse"
            if broad_available
            else "fine" if fine_available else "alphabetical"
        )
        control_genes = {
            str(gene)
            for state in states
            for gene in state.store.control_genes
        }
        gene_counts = {
            gene: sum(state.store.full_gene_count(gene) for state in states)
            for gene in union_genes
        }
        show_controls = any(state.show_controls for state in states)
        # One mode for the pair, decided over the union panel (controls
        # included, like the standalone path's ``len(store.genes)``).
        panel_mode = (
            GENE_PANEL_MODE_SELECTION
            if any(
                gene_panel_mode_for(state.dataset, len(union_genes))
                == GENE_PANEL_MODE_SELECTION
                for state in states
            )
            else GENE_PANEL_MODE_FULL
        )
        if panel_mode == GENE_PANEL_MODE_SELECTION:
            # Too many features to draw or tick them all: start empty.
            enabled: set[str] = set()
        else:
            enabled = {
                gene
                for gene in union_genes
                if show_controls or gene not in control_genes
            }
        summary = (
            f"Shared paired panel: {len(union_genes)} unique genes across "
            f"{len(states)} datasets."
        )

        for state in states:
            self._regroup_gene_store_for_visuals(
                state.store, coarse_scheme.visuals
            )
            state.gene_visuals = coarse_scheme.visuals
            state.reference = reference
            state.reference_source = "paired union"
            state.reference_summary = summary
            state.broad_ordering_available = broad_available
            state.fine_ordering_available = fine_available
            state.coarse_scheme = coarse_scheme
            state.fine_scheme = fine_scheme
            state.ordering = ordering
            state.color_kind = "coarse"
            state.panel_genes = list(union_genes)
            state.panel_gene_counts = dict(gene_counts)
            state.panel_control_genes = set(control_genes)
            state.show_controls = show_controls
            # Keep the shared control vocabulary in every state, including genes
            # absent from that platform.  Renderer methods continue to consult
            # ``store.gene_offsets`` before scheduling work, so a platform-only
            # gene is checked consistently in the UI but rebuilt only where it
            # actually has points.
            state.enabled_genes = set(enabled)
            state.panel_mode = panel_mode
            # One allocator per state, kept in lock step: every paired toggle
            # applies the same gene list to both states in the same order and
            # the cap is checked once for the pair before either changes, so
            # lowest-free-slot allocation gives each gene the same slot (and
            # colour) on both platforms.  Separate instances keep each state's
            # release/repaint bookkeeping (which reads ``allocator.genes``)
            # independent.
            state.slot_allocator = (
                GeneSlotAllocator(GENE_SELECTION_SLOT_CAP)
                if panel_mode == GENE_PANEL_MODE_SELECTION
                else None
            )

    def _apply_paired_gene_build(
        self,
        generation: int,
        pair_id: str,
        payloads: dict[str, dict],
        token: Event | None,
    ) -> None:
        if token is not None:
            self._finish_task_token("transcripts", token)
        session = self._paired_session
        if (
            generation != self._gene_build_generation
            or session is None
            or session.contract.pair_id != pair_id
            or (token is not None and token.is_set())
            or any(not self._transcript_payload_is_current(ds, payload) for ds, payload in payloads.items())
            or any(tuple(identity) != self._transcript_source_identity(ds)
                   for payload in payloads.values()
                   for ds, identity in payload.get("paired_source_identities", {}).items())
            or any(payload.get("display_points_key") is not None
                   and payload["display_points_key"] != session.contract.profile(ds).points_key
                   for ds, payload in payloads.items())
        ):
            return
        self._gene_build_worker = None
        self._end_progress("transcripts")
        registry = self._paired_registry
        if registry is None:
            return
        total_points = 0
        paired_states: list[GeneInspectorState] = []
        for platform in ("MERSCOPE", "XENIUM"):
            payload = payloads.get(platform)
            if payload is None:
                continue
            store = payload["store"]
            if store.total_points == 0 or not store.genes:
                continue
            state = self._new_gene_inspector_state(platform, payload)
            self._gene_inspector_states[platform] = state
            paired_states.append(state)
            if store.cell_transcript_index is not None:
                self._cache_cell_transcript_index(platform, store.cell_transcript_index,
                                                  (state.assignment_source, state.analysis_id))
            total_points += int(store.total_points)

        self._harmonize_paired_gene_states(paired_states)
        tasks = []
        for state in paired_states:
            store = state.store
            state.group_display_ranges = [[] for _ in store.group_symbols]
            state.group_shown_masks = [
                np.zeros(len(coords), dtype=bool) for coords in store.group_coords
            ]
            tasks.extend(
                (lambda state=state, gi=gi: self._create_paired_gene_group_layer(state, gi, defer_add=True))
                for gi in range(len(store.group_symbols))
            )

        def finish():
            self._finish_paired_gene_build(paired_states, payloads, registry, total_points)

        if self._gene_layer_count_chunked(len(tasks), total_points):
            # Large pairs: one layer per two Qt event-loop turns across both
            # platforms, with a k/N layers count, like the single-dataset build.
            self._start_gene_layer_chain(
                paired_states,
                tasks,
                "Paired: creating the transcript layers…",
                finish=finish,
                on_memory_error=self._paired_gene_layers_out_of_memory,
            )
            return
        for task in tasks:
            task()()
        finish()

    def _create_paired_gene_group_layer(self, state: GeneInspectorState, gi: int, defer_add: bool = False):
        """Create a paired group layer; with ``defer_add`` return a callable that registers it."""
        symbol = state.store.group_symbols[gi]
        coords, colors, sizes, ranges, shown = self._gene_group_arrays(state, gi)
        state.group_display_ranges[gi] = ranges
        identity = LayerIdentity(state.dataset, "genes", channel=str(symbol))
        add = self._create_gene_points_layer(
            str(symbol),
            symbol,
            state.spot_size,
            coords,
            colors,
            sizes,
            shown=shown,
            paired_identity=identity,
            defer_add=True,
        )

        def finish():
            layer = add()
            state.layer_names.append(str(layer.name))
            return layer

        return finish if defer_add else finish()

    def _paired_gene_layers_out_of_memory(self) -> None:
        self._teardown_paired_gene_inspector()
        self._set_status("Paired: out of memory while creating the transcript layers.")
        log.error("Paired: out of memory while creating the transcript layers.")

    def _finish_paired_gene_build(self, paired_states, payloads: dict, registry, total_points: int) -> None:
        total_layers = sum(len(state.layer_names) for state in paired_states)
        if total_layers:
            self._remove_paired_anchor()
            registry.repair_order()
        if paired_states and self._gene_inspector_widget is not None:
            self._populate_gene_inspector(paired_states[0])
            try:
                self._gene_inspector_widget.show()
            except Exception:
                pass
        cache_hits = sum(
            bool(payload.get("cache_hit")) for payload in payloads.values()
        )
        if cache_hits == len(payloads) and payloads:
            cache_status = " restored from persistent cache"
        elif cache_hits:
            cache_status = f" ({cache_hits}/{len(payloads)} restored from cache)"
        else:
            cache_status = ""
        self._set_status(
            f"Paired transcripts{cache_status}: {total_points:,} points in "
            f"{total_layers} platform-qualified layer(s)."
        )
        self._schedule_canvas_visibility_repair("PAIRED")

    def _handle_paired_gene_build_error(
        self, generation: int, exc, token: Event | None
    ) -> None:
        if token is not None:
            self._finish_task_token("transcripts", token)
        if generation != self._gene_build_generation:
            return
        self._gene_build_worker = None
        self._end_progress("transcripts")
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        self._set_status(f"Paired transcript load failed: {message}")
        log.error("Paired transcript load failed: %s", message)

    def _teardown_paired_gene_inspector(self, *, clear_widget: bool = True) -> None:
        token = self._task_cancel_events.pop("transcripts", None)
        if token is not None:
            token.set()
        self._task_keys.pop("transcripts", None)
        self._gene_build_generation += 1
        self._gene_build_worker = None
        self._invalidate_cell_inspection(None)
        for platform in ("MERSCOPE", "XENIUM"):
            state = self._gene_inspector_states.pop(platform, None)
            if state is not None:
                self._cancel_gene_layer_chain(state)
            if state is not None and state.rebuild_timer is not None:
                state.rebuild_timer.stop()
        registry = self._paired_registry
        if registry is not None:
            for key in list(registry.slot_keys):
                if key.role == "genes":
                    self._remove_paired_slot(key)
        if clear_widget and self._gene_inspector_widget is not None:
            self._gene_inspector_widget.clear()

    def open_gene_inspector(self, dataset_name: str, reuse_cached: bool = False):
        if self._paired_session is not None:
            return self._open_paired_gene_inspector()
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return
        ds = str(dataset_name).upper()
        if self._uses_lazy_cell_queries(ds):
            # Never the eager build (it would stream ~1.4e9 rows twice): the
            # Atera engine streams once into a nested hash sample ("full") or
            # serves a density overview plus per-gene reads ("lazy").
            return self._open_atera_gene_inspector(ds, reuse_cached=reuse_cached)
        session = self._dataset_sessions.get(ds)
        self._publish_transcript_sources()
        if (reuse_cached and session is not None and session.gene_payload is not None
                and self._transcript_payload_is_current(ds, session.gene_payload)):
            self._teardown_gene_inspector(ds)
            self._gene_build_generation += 1
            generation = self._gene_build_generation
            self._begin_progress("transcripts", f"{ds}: restoring prepared transcripts…")
            self._apply_gene_inspector_build(
                generation, ds, dict(session.gene_payload), token=None
            )
            return
        try:
            (points_key, points_obj, x_col, y_col, assignment_col, gene_col,
             background_col) = self._resolve_gene_points_columns()
        except Exception as exc:
            self._set_status(f"{ds} inspect genes failed: {exc}")
            return
        if gene_col is None:
            self._set_status(f"{ds} has no gene/feature-name column in points[{points_key}].")
            return

        # Tear down any prior gene inspector layers before rebuilding.
        self._teardown_gene_inspector(ds)
        self._publish_transcript_sources()
        gc.collect()

        self._gene_build_generation += 1
        generation = self._gene_build_generation
        max_points = self._gene_max_render_points()
        random_state = int(getattr(self.args, "random_state", 42))
        cfg = self.datasets.get(ds)
        zarr_path = getattr(cfg, "zarr_path", None)
        source_key, analysis_id = self._transcript_source_identity(ds)
        metadata = self._transcript_source_metadata(ds)
        status_col = (metadata or {}).get("status_column")
        task_key = (ds, str(points_key), source_key, analysis_id, max_points, random_state)
        cancel_token = self._begin_task_token("transcripts", task_key)
        if cancel_token is None:
            self._set_status(f"{ds}: transcript build is already running.")
            return
        build_cell_index = self._eager_cell_index_wanted(ds, assignment_col)
        self._begin_progress(
            "transcripts",
            f"{ds}: loading per-gene transcripts for {points_key}...",
        )

        def compute():
            t0 = time.time()
            resolution = None

            def resolve_reference(genes):
                nonlocal resolution
                resolution = resolve_cell_type_marker_reference(zarr_path, genes)
                return resolution.reference

            # The transcript store's first streaming pass discovers the exact
            # panel, then resolves embedded/sidecar/bundled reference metadata
            # before symbols and point groups are assigned.
            with self._store_io_slots:
                self._raise_if_task_cancelled(cancel_token.is_set, ds)
                cache_request = make_transcript_cache_request(
                    zarr_path=zarr_path,
                    points_key=points_key,
                    x_col=x_col,
                    y_col=y_col,
                    gene_col=gene_col,
                    assignment_col=assignment_col,
                    background_col=background_col,
                    max_points=max_points if max_points > 0 else None,
                    random_state=random_state,
                    build_cell_index=build_cell_index,
                    assignment_source=source_key,
                    analysis_id=analysis_id,
                    status_col=status_col,
                )
                payload = (
                    load_transcript_payload(
                        cache_request,
                        cancel_check=cancel_token.is_set,
                    )
                    if cache_request is not None
                    else None
                )
                if payload is None:
                    store = build_gene_point_groups(
                        points_obj,
                        x_col=x_col,
                        y_col=y_col,
                        gene_col=gene_col,
                        assignment_col=assignment_col,
                        background_col=background_col,
                        reference_resolver=resolve_reference,
                        max_points=max_points if max_points > 0 else None,
                        random_state=random_state,
                        build_cell_index=build_cell_index,
                        cancel_check=cancel_token.is_set,
                        status_col=status_col,
                        progress=lambda done, n: self._report_progress(
                            "transcripts", done, n,
                            text=f"{ds}: streaming transcripts for {points_key}", unit="partition reads",
                        ),
                    )
                    payload = {
                        "points_key": points_key,
                        "store": store,
                        "reference": (
                            None if resolution is None else resolution.reference
                        ),
                        "reference_resolution": resolution,
                        "cache_hit": False,
                    }
                    if not cancel_token.is_set() and cache_request is not None:
                        payload["cache_saved"] = save_transcript_payload(
                            cache_request,
                            payload,
                            cancel_check=cancel_token.is_set,
                        )
            payload["build_seconds"] = time.time() - t0
            payload["assignment_source"] = source_key
            payload["analysis_id"] = analysis_id
            return payload

        if thread_worker is None:
            try:
                payload = compute()
            except Exception as exc:
                self._handle_gene_inspector_build_error(generation, ds, exc, cancel_token)
                return
            self._apply_gene_inspector_build(generation, ds, payload, cancel_token)
            return

        worker = thread_worker(compute)()
        worker.returned.connect(
            lambda payload, gen=generation, d=ds, token=cancel_token: self._apply_gene_inspector_build(
                gen, d, payload, token
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, d=ds, token=cancel_token: self._handle_gene_inspector_build_error(
                gen, d, exc, token
            )
        )
        self._gene_build_worker = worker
        worker.start()

    def _apply_gene_inspector_build(
        self, generation: int, ds: str, payload: dict, token: Event | None = None
    ):
        if token is not None:
            self._finish_task_token("transcripts", token)
        if (
            generation != self._gene_build_generation
            or self.active_dataset != ds
            or not self._transcript_payload_is_current(ds, payload)
            or (token is not None and token.is_set())
        ):
            return
        self._gene_build_worker = None
        self._end_progress("transcripts")
        store = payload["store"]
        session = self._dataset_sessions.get(ds)
        if session is not None:
            session.gene_payload = dict(payload)
            session.last_used = time.monotonic()
        points_key = str(payload["points_key"])
        atera = payload.get("atera")
        if (store.total_points == 0 and atera is None) or not store.genes:
            self._set_status(f"{ds} inspect genes: no transcripts found.")
            return

        reference = payload.get("reference")
        resolution = payload.get("reference_resolution")
        # Two precomputed schemes over the same symbols (so switching only
        # recolours). Without a reference both fall back to the rainbow and only
        # A–Z ordering is offered.
        coarse_scheme = build_cell_type_gene_visuals(store.genes, reference, kind="coarse")
        fine_scheme = build_cell_type_gene_visuals(store.genes, reference, kind="fine")
        broad_available = bool(
            reference and any(bool(info.get("broad")) for info in reference.values())
        )
        fine_available = bool(
            reference and any(bool(info.get("fine")) for info in reference.values())
        )
        gene_visuals = store.gene_visuals or coarse_scheme.visuals
        ordering = "coarse" if broad_available else "fine" if fine_available else "alphabetical"

        hide_assigned = bool(getattr(self.args, "gene_hide_assigned", False))
        hide_background = bool(getattr(self.args, "gene_hide_background", False))
        show_controls = bool(getattr(self.args, "gene_show_controls", False))
        spot_size = float(getattr(self.args, "gene_spot_size", DEFAULT_GENE_SPOT_SIZE))
        panel_mode = gene_panel_mode_for(ds, len(store.genes))
        if panel_mode == GENE_PANEL_MODE_SELECTION:
            # Too many features to draw or tick them all: start empty, search first.
            enabled = set()
        else:
            enabled = {g for g in store.genes if show_controls or g not in store.control_genes}

        timer = QTimer()
        timer.setSingleShot(True)
        state = GeneInspectorState(
            dataset=ds,
            points_key=points_key,
            assignment_source=str(payload.get("assignment_source", "native")),
            analysis_id=str(payload.get("analysis_id", "")),
            store=store,
            gene_visuals=gene_visuals,
            layer_names=[],
            enabled_genes=enabled,
            spot_size=spot_size,
            hide_assigned=hide_assigned,
            hide_background=hide_background,
            show_controls=show_controls,
            rebuild_timer=timer,
            pending_groups=set(),
            highlighted_genes=[],
            group_display_ranges=[[] for _ in store.group_symbols],
            group_shown_masks=[
                np.zeros(len(coords), dtype=bool) for coords in store.group_coords
            ],
            reference=reference,
            reference_source=getattr(resolution, "source", ""),
            reference_summary=getattr(
                resolution,
                "summary",
                "No cell-type marker reference matched this gene panel.",
            ),
            broad_ordering_available=broad_available,
            fine_ordering_available=fine_available,
            coarse_scheme=coarse_scheme,
            fine_scheme=fine_scheme,
            ordering=ordering,
            color_kind="coarse",
            colour_by_assignment=False,
            panel_mode=panel_mode,
            slot_allocator=(
                GeneSlotAllocator(GENE_SELECTION_SLOT_CAP)
                if panel_mode == GENE_PANEL_MODE_SELECTION
                else None
            ),
        )
        timer.timeout.connect(lambda d=ds: self._flush_gene_group_rebuild(d))
        self._gene_inspector_states[ds] = state
        # Transcripts (re)loaded: clear stale selections, then install the compact
        # exact per-cell index produced by the same background streaming pass.
        self._invalidate_cell_inspection(ds)
        if store.cell_transcript_index is not None:
            self._cache_cell_transcript_index(ds, store.cell_transcript_index,
                                              (state.assignment_source, state.analysis_id))

        # Create each layer already populated with its enabled genes' points +
        # per-point colours + symbol. Building populated (vs. empty then growing)
        # avoids napari's data-resize path that both drops the per-point symbol
        # back to the default disc and can reset colours to white.
        n_groups = len(store.group_symbols)
        if self._gene_layers_chunked(store):
            # Large stores: one group per two Qt event-loop turns (add hidden,
            # then show), so the window repaints and the progress bar moves.
            self._start_gene_layer_chain(
                [state],
                [
                    (lambda gi=gi: self._create_gene_group_layer(state, gi, defer_add=True))
                    for gi in range(n_groups)
                ],
                f"{ds}: creating the transcript layers…",
                finish=lambda: self._finish_gene_inspector_build(state, payload),
                on_memory_error=lambda: self._single_gene_layers_out_of_memory(state, payload),
            )
            return
        try:
            for gi in range(n_groups):
                self._create_gene_group_layer(state, gi)
        except MemoryError:
            if atera is None:
                raise
            # Atera layers are the bulk of the per-point memory: tear the
            # partial layers down and reload at half the budget.
            state.atera = atera
            self._atera_layers_out_of_memory(ds, atera)
            return
        self._finish_gene_inspector_build(state, payload)

    def _gene_layers_chunked(self, store) -> bool:
        """Create the gene layers over several event-loop turns (large stores only)."""
        return self._gene_layer_count_chunked(len(store.group_symbols), int(store.total_points))

    def _gene_layer_count_chunked(self, n_layers: int, total_points: int) -> bool:
        threshold = int(getattr(self.args, "gene_layer_chunk_min_points", GENE_LAYER_CHUNK_MIN_POINTS) or 0)
        return threshold > 0 and int(n_layers) > 1 and int(total_points) >= threshold

    def _defer_gene_layer_step(self, step) -> None:
        """Run ``step`` on a later Qt event-loop turn (tests swap this out).

        A short non-zero delay, not 0: a chain of zero-timers can starve the
        other timers and the repaint on macOS, so the bar would not move.
        """
        QTimer.singleShot(GENE_LAYER_CHUNK_DELAY_MS, step)

    def _defer_gene_layer_finish(self, step) -> None:
        """Re-check a chain's finish later while a dataset switch loads (tests swap this out)."""
        QTimer.singleShot(GENE_LAYER_SWITCH_POLL_MS, step)

    def _create_gene_group_layer(self, state: GeneInspectorState, gi: int, defer_add: bool = False):
        """Create group ``gi``'s layer; with ``defer_add`` return a callable that adds it."""
        symbol = state.store.group_symbols[gi]
        coords, colors, sizes, ranges, shown = self._gene_group_arrays(state, gi)
        state.group_display_ranges[gi] = ranges
        layer_name = self._gene_layer_name(state.dataset, symbol)
        add = self._create_gene_points_layer(
            layer_name, symbol, state.spot_size, coords, colors, sizes, shown=shown, defer_add=True,
        )

        def finish():
            layer = add()
            state.layer_names.append(layer_name)
            return layer

        return finish if defer_add else finish()

    def _start_gene_layer_chain(self, states, tasks, label: str, finish, on_memory_error) -> None:
        """Create gene layers over several Qt event-loop turns.

        ``tasks`` hold one callable per layer: it builds the layer's arrays
        and napari layer without adding it and returns an ``add()`` callable.
        Each layer takes two turns: build, then add on the next turn (where
        napari slices it and vispy uploads and draws its points), so the two
        costs never share one stall. ``finish()`` runs on a turn of its own
        after the last layer. ``on_memory_error()`` handles a MemoryError
        in any step. The chain belongs to ``states``: it stops as soon as one
        of them is no longer the registered state of its dataset (teardown,
        session apply or a newer build), and only then. While a dataset
        switch is loading it keeps adding layers without reporting (the
        switch reset the stages) and holds ``finish()`` back until the switch
        fails (the dataset stays: bar restored, finish runs) or succeeds
        (the apply tears the states down and the chain stops).
        """
        chain = object()
        self._gene_layer_chain = chain
        for state in states:
            state.layer_chain = chain
        self._begin_progress(
            GENE_LAYERS_PROGRESS_KEY, label, total=len(tasks), status=False, unit="layers",
        )
        run = SimpleNamespace(chain=chain, states=tuple(states), tasks=list(tasks), finish=finish,
                              on_memory_error=on_memory_error, add=None, label=str(label),
                              done=0, progress_suspended=False)
        self._defer_gene_layer_step(lambda: self._gene_layer_step(run, 0, "build"))

    def _dataset_switch_pending(self) -> bool:
        """True while a requested dataset switch (standalone, paired or registration) is loading.

        The outgoing dataset stays active until the new session is applied
        (which tears its gene states down) or the load fails (which keeps it).
        """
        if getattr(self, "_dataset_load_worker", None) is not None:
            return True
        return "registration_load" in getattr(self, "_registration_worker_tokens", {})

    def _sync_gene_layer_chain_progress(self, run) -> bool:
        """Suspend the chain's bar while a switch is pending; restore it after a failed one.

        A switch request resets every progress stage, so reports would go
        nowhere. Returns True when the chain may report progress.
        """
        if self._dataset_switch_pending():
            run.progress_suspended = True
            return False
        if run.progress_suspended:
            run.progress_suspended = False
            self._begin_progress(
                GENE_LAYERS_PROGRESS_KEY, run.label, total=len(run.tasks), status=False, unit="layers",
            )
            if run.done:
                self._report_progress(GENE_LAYERS_PROGRESS_KEY, run.done, len(run.tasks), unit="layers", force=True)
        return True

    def _gene_layer_chain_owned(self, run) -> bool:
        if getattr(self, "_gene_layer_chain", None) is not run.chain:
            return False
        return all(
            self._gene_inspector_states.get(state.dataset) is state and state.layer_chain is run.chain
            for state in run.states
        )

    def _gene_layer_step(self, run, index: int, phase: str) -> None:
        """One turn of the chunked layer creation, then the next turn or the finish."""
        if getattr(self, "_gene_layer_chain", None) is not run.chain:
            return  # a newer build owns the progress stage
        if not self._gene_layer_chain_owned(run):
            # Torn down or superseded mid-way: stop quietly. Staleness is
            # decided by ownership, not by ``_gene_build_generation``:
            # ``_cancel_dataset_background_tasks`` bumps the generation before
            # a dataset switch that may still fail and keep this dataset, so
            # a registered state is finished (its payload is already loaded)
            # until a teardown or a session apply removes it.
            self._gene_layer_chain = None
            self._end_progress(GENE_LAYERS_PROGRESS_KEY)
            return
        n_layers = len(run.tasks)
        reporting = self._sync_gene_layer_chain_progress(run)
        if phase == "finish" and not reporting:
            # A dataset switch is loading: the finish (status text, inspector
            # population, Atera install, session eviction) belongs to this
            # dataset only if the switch fails, so wait. A successful switch
            # tears the states down and the ownership check above stops here.
            self._defer_gene_layer_finish(lambda: self._gene_layer_step(run, index, "finish"))
            return
        t0 = time.perf_counter()
        try:
            if phase == "build" and index < n_layers:
                run.add = run.tasks[index]()
                next_step = (index, "add")
            elif phase == "add":
                add, run.add = run.add, None
                if add is not None:
                    add()
                run.done = index + 1
                if reporting:
                    self._report_progress(GENE_LAYERS_PROGRESS_KEY, index + 1, n_layers, unit="layers", force=True)
                next_step = (index + 1, "build") if index + 1 < n_layers else (n_layers, "finish")
            else:
                next_step = None
        except MemoryError:
            self._gene_layer_chain = None
            for state in run.states:
                state.layer_chain = None
            self._end_progress(GENE_LAYERS_PROGRESS_KEY)
            run.on_memory_error()
            return
        log.debug("Gene layer %d/%d %s step took %.2fs", index + 1, n_layers, phase, time.perf_counter() - t0)
        if next_step is not None:
            self._defer_gene_layer_step(lambda: self._gene_layer_step(run, *next_step))
            return
        self._gene_layer_chain = None
        for state in run.states:
            state.layer_chain = None
        try:
            run.finish()
        finally:
            self._end_progress(GENE_LAYERS_PROGRESS_KEY)

    def _single_gene_layers_out_of_memory(self, state: GeneInspectorState, payload: dict) -> None:
        ds = state.dataset
        atera = payload.get("atera")
        if atera is not None:
            state.atera = atera
            self._atera_layers_out_of_memory(ds, atera)
        else:
            self._teardown_gene_inspector(ds)
            self._set_status(f"{ds}: out of memory while creating the transcript layers.")
            log.error("[%s] Out of memory while creating the transcript layers.", ds)

    def _finish_gene_inspector_build(self, state: GeneInspectorState, payload: dict) -> None:
        """After the gene layers exist: order them, install Atera, fill the widget."""
        ds = state.dataset
        store = state.store
        atera = payload.get("atera")
        resolution = payload.get("reference_resolution")
        try:
            # Pin the (long) gene-layer block to the bottom of the layer list so it
            # stays below images and masks regardless of which background load finishes
            # first. Layers added later by napari sit on top, so without this the
            # slow-to-build transcripts would land at the top.
            self._move_gene_layers_to_bottom(state)
            if atera is not None:
                state.atera = atera
                self._atera_install(state)
        except MemoryError:
            if atera is None:
                raise
            state.atera = atera
            self._atera_layers_out_of_memory(ds, atera)
            return
        layer_names = state.layer_names

        if self._gene_inspector_widget is not None:
            self._populate_gene_inspector(state)
            try:
                self._gene_inspector_widget.show()
                self._gene_inspector_widget.raise_()
            except Exception:
                pass

        source_total = int(store.source_total_points if store.source_total_points is not None else store.total_points)
        if atera is not None:
            self._set_status(self._atera_status_text(state, payload))
        elif bool(payload.get("cache_hit")):
            self._set_status(
                f"{ds} transcripts restored from persistent cache in "
                f"{float(payload.get('build_seconds', 0.0)):.1f}s. "
                "Click on any transcript to highlight that gene."
            )
        else:
            self._set_status("Click on any transcript to highlight that gene")
        log.info(
            "[%s] Gene inspector: genes=%s source_points=%s rendered_points=%s layers=%s "
            "sampled=%s reference=%s build=%.1fs",
            ds, len(store.genes), source_total, store.total_points, len(layer_names), store.sampled,
            getattr(resolution, "summary", "none"),
            float(payload.get("build_seconds", 0.0)),
        )
        self._evict_dataset_sessions()
        if layer_names:
            self._schedule_canvas_visibility_repair(ds)

    def _handle_gene_inspector_build_error(
        self, generation: int, ds: str, exc, token: Event | None = None
    ):
        if token is not None:
            self._finish_task_token("transcripts", token)
        if generation != self._gene_build_generation:
            return
        self._gene_build_worker = None
        self._end_progress("transcripts")
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        self._set_status(f"{ds} inspect genes failed: {message}")
        log.error("[%s] Gene inspector build failed: %s", ds, message)

    def _gene_group_arrays(self, state: GeneInspectorState, gi: int):
        """Return one group's fixed arrays, click ranges, and visibility mask."""
        store = state.store
        gcoords = store.group_coords[gi]
        if state.colour_by_assignment:
            gcolors = np.empty((len(gcoords), 4), dtype=np.float32)
        else:
            gcolors = store.group_colors[gi]
        display_ranges: list[tuple[int, int, str]] = []
        for gene in store.genes:
            entry = store.gene_offsets.get(gene)
            if entry is None or entry[0] != gi:
                continue
            _g, fg_start, fg_end, bg_end = entry
            display_ranges.append((int(fg_start), int(bg_end), str(gene)))
            if state.colour_by_assignment:
                gcolors[fg_start:fg_end] = GENE_ASSIGNED_RGBA
                gcolors[fg_end:bg_end] = GENE_UNASSIGNED_RGBA
        shown = self._gene_group_shown_mask(state, gi)
        sizes = self._gene_group_size_array(state, len(gcoords), display_ranges)
        return gcoords, gcolors, sizes, display_ranges, shown

    def _gene_group_shown_mask(self, state: GeneInspectorState, gi: int) -> np.ndarray:
        store = state.store
        if state.group_shown_masks is None:
            state.group_shown_masks = [
                np.zeros(len(coords), dtype=bool) for coords in store.group_coords
            ]
        shown = state.group_shown_masks[gi]
        shown.fill(False)
        overview = bool(getattr(state, "overview_visible", False))
        # A capped all-genes view (Atera) draws only the leading nested
        # sub-sample of the genes the overview alone shows; ticked genes
        # always draw their whole runs.
        capped = getattr(store, "overview_offsets", None) if overview else None
        for gene in store.genes:
            entry = store.gene_offsets.get(gene)
            if entry is None or int(entry[0]) != int(gi):
                continue
            ticked = gene in state.enabled_genes
            if not ticked and not (
                overview and gene not in store.control_genes
            ):
                continue
            _group, fg_start, fg_end, bg_end = entry
            fg_stop, bg_stop = fg_end, bg_end
            if capped is not None and not ticked:
                fg_stop, bg_stop = capped.get(gene, (fg_end, bg_end))
            if not state.hide_assigned:
                shown[int(fg_start):int(fg_stop)] = True
            if not state.hide_background:
                shown[int(fg_end):int(bg_stop)] = True
        return shown

    def _gene_group_size_array(self, state: GeneInspectorState, n_points: int, ranges: list[tuple[int, int, str]]):
        highlighted_genes = set(state.highlighted_genes or [])
        if not highlighted_genes or n_points <= 0:
            return None
        if not any(gene in highlighted_genes for _start, _end, gene in ranges):
            return None
        sizes = np.full(int(n_points), float(state.spot_size), dtype=np.float32)
        for start, end, gene in ranges:
            if gene in highlighted_genes:
                sizes[int(start):int(end)] = float(GENE_HIGHLIGHT_SPOT_SIZE)
        return sizes

    def _create_gene_points_layer(
        self,
        name,
        symbol,
        spot_size,
        coords,
        colors,
        sizes=None,
        shown=None,
        paired_identity: LayerIdentity | None = None,
        defer_add: bool = False,
    ):
        """Add a Points layer pre-populated with data + per-point colour + symbol.

        On a real napari viewer (and for paired slots) the layer is a
        :class:`FastPoints`, which spares napari's per-point symbol
        loop on every draw (about 3.5 s for an 11M-point layer), and it is
        styled before it is added, so the styling never redraws it. With
        ``defer_add`` the layer is built but not added: a zero-argument
        callable is returned that adds it and returns it, so a chunked build
        can add (and draw) it on a later event-loop turn.
        """
        size = sizes if sizes is not None else float(spot_size)
        kwargs = dict(
            name=name,
            size=size,
            opacity=1.0,
            visible=True,
            symbol=str(symbol),
            shown=np.ones(len(coords), dtype=bool) if shown is None else shown,
        )

        def _points(factory):
            try:
                return factory(coords, face_color=colors, border_color=colors, **kwargs)
            except TypeError:
                return factory(coords, face_color=colors, edge_color=colors, **kwargs)

        if paired_identity is not None or isinstance(self.viewer, ViewerModel):
            layer = _points(FastPoints)
            self._style_gene_points_layer(layer, symbol)
            if defer_add:
                # Compute (and cache) the min/max data extent on this turn,
                # not on the add turn, where the layer list needs it.
                layer._extent_data

            def add():
                if paired_identity is None:
                    return self.viewer.add_layer(layer)
                if self._paired_registry is None:
                    raise RuntimeError("Paired layer registry is unavailable.")
                self._paired_registry.register_layer(paired_identity, layer)
                return layer
        else:
            def add():
                added = _points(self.viewer.add_points)
                self._style_gene_points_layer(added, symbol)
                return added
        return add if defer_add else add()

    def _style_gene_points_layer(self, layer, symbol) -> None:
        # Antialiasing lets sub-pixel spots contribute partial opacity so density
        # structure shows when zoomed out; the min canvas-size floor is dropped so
        # spots actually shrink with zoom instead of staying a fixed 2px blanket.
        antialiasing = float(getattr(self.args, "gene_antialiasing", 1.0))
        min_px = float(getattr(self.args, "gene_min_canvas_px", 0.0))
        for attr, value in (("antialiasing", antialiasing), ("border_width", 0.0), ("symbol", str(symbol))):
            try:
                setattr(layer, attr, value)
            except Exception:
                pass
        try:
            layer.canvas_size_limits = (min_px, 10000.0)
        except Exception:
            pass

    def _move_gene_layers_to_bottom(self, state: GeneInspectorState):
        """Move this dataset's gene Points layers to the bottom of the layer list.

        Preserves their relative order (first symbol group lowest). Silently no-ops
        when the layer list doesn't support reordering (e.g. the test fake viewer).
        """
        layers = self.viewer.layers
        names = list(state.layer_names)
        try:
            indices = [i for i, layer in enumerate(layers) if str(getattr(layer, "name", "")) in set(names)]
            if not indices:
                return
            if hasattr(layers, "move_multiple"):
                layers.move_multiple(sorted(indices), 0)
            elif hasattr(layers, "move"):
                # Move each gene layer to the front, last-to-first, so the final
                # bottom block keeps the original symbol-group order.
                for name in reversed(names):
                    src = next((i for i, layer in enumerate(layers) if str(getattr(layer, "name", "")) == name), None)
                    if src is not None:
                        layers.move(src, 0)
        except Exception as exc:  # pragma: no cover - defensive; ordering is cosmetic
            log.debug("Could not reorder gene layers to bottom: %s", exc)

    def _set_gene_layer_colors(self, layer, colors, symbol):
        if not len(getattr(layer, "data", ())):
            return
        try:
            layer.face_color = colors
        except Exception:
            pass
        try:
            layer.border_color = colors
        except (AttributeError, TypeError):
            try:
                layer.edge_color = colors
            except Exception:
                pass
        try:
            layer.symbol = str(symbol)
        except Exception:
            pass

    def _rebuild_gene_group_layers(self, state: GeneInspectorState, group_indices=None):
        """Refresh only per-point ``shown`` masks for gene/filter changes."""
        store = state.store
        if group_indices is None:
            group_indices = range(len(store.group_symbols))
        for gi in group_indices:
            if gi < 0 or gi >= len(state.layer_names):
                continue
            layer = self._get_layer_by_name(state.layer_names[gi])
            if layer is None:
                continue
            shown = self._gene_group_shown_mask(state, gi)
            try:
                layer.shown = shown
            except Exception:
                # Older/fake layers may not expose ``shown``.  Keep a plain
                # attribute so tests and downstream adapters still see the mask.
                setattr(layer, "shown", np.asarray(shown, dtype=bool))

    def _recolor_gene_group_layers(self, state: GeneInspectorState, group_indices=None):
        store = state.store
        if group_indices is None:
            group_indices = range(len(store.group_symbols))
        for gi in group_indices:
            if gi < 0 or gi >= len(state.layer_names):
                continue
            layer = self._get_layer_by_name(state.layer_names[gi])
            if layer is None:
                continue
            _coords, colors, _sizes, ranges, _shown = self._gene_group_arrays(state, gi)
            if state.group_display_ranges is not None and gi < len(state.group_display_ranges):
                state.group_display_ranges[gi] = ranges
            self._set_gene_layer_colors(layer, colors, store.group_symbols[gi])

    def _schedule_gene_group_rebuild(self, state: GeneInspectorState, group_index: int):
        if state.pending_groups is None:
            state.pending_groups = set()
        state.pending_groups.add(int(group_index))
        if state.rebuild_timer is not None:
            state.rebuild_timer.start(GENE_REBUILD_DEBOUNCE_MS)
        else:
            self._rebuild_gene_group_layers(state, group_indices={int(group_index)})

    def _flush_gene_group_rebuild(self, ds: str):
        state = self._gene_inspector_states.get(str(ds).upper())
        if state is None:
            return
        groups = state.pending_groups or set()
        state.pending_groups = set()
        self._rebuild_gene_group_layers(state, group_indices=sorted(groups) if groups else None)

    @staticmethod
    def _event_canvas_position(event) -> np.ndarray | None:
        """Return a copied 2D canvas-pixel position for drag discrimination."""
        value = getattr(event, "pos", None)
        if value is None:
            return None
        try:
            position = np.asarray(value, dtype=float).ravel()
        except Exception:
            return None
        if position.size < 2 or not np.isfinite(position[:2]).all():
            return None
        return position[:2].copy()

    @staticmethod
    def _snapshot_pick_event(event):
        """Capture the world-space fields needed after napari mutates the event."""
        values = {}
        for name in ("position", "view_direction", "dims_displayed", "viewbox"):
            value = getattr(event, name, None)
            if value is None:
                values[name] = None
                continue
            try:
                values[name] = np.asarray(value).copy()
            except Exception:
                values[name] = value
        return SimpleNamespace(**values)

    def _on_viewer_mouse_press(self, _viewer, event):
        """Defer inspection hit-testing until release of a genuine click.

        napari keeps generator callbacks alive across press, move, and release.
        Yielding immediately lets its native pan handler start without waiting
        for Points ``get_value`` calls or a GeoPandas spatial-index query.
        """
        event_type = str(getattr(event, "type", "mouse_press"))
        if "press" not in event_type:
            return
        if self._umap_lasso_armed:
            # "Draw region of interest" is armed: this drag draws a lasso
            # instead of panning or picking (in either pane of a pair).
            yield from self._spatial_lasso_gesture(event)
            return
        registration = self._registration_controller()
        if registration is not None:
            gesture = registration.mouse_gesture(event)
            if gesture is not None:
                yield from gesture
                return
            if registration.is_active():
                return  # plain pan; no transcript/cell picking on registration images
        pick_event = self._snapshot_pick_event(event)
        press_position = self._event_canvas_position(event)
        dragged = False

        # Return control to napari before doing any transcript/cell hit-testing.
        yield
        while str(getattr(event, "type", "")) == "mouse_move":
            current_position = self._event_canvas_position(event)
            if press_position is None or current_position is None:
                # Without canvas coordinates, any move is safest to classify as
                # a drag: panning responsiveness takes priority over inspection.
                dragged = True
            elif np.linalg.norm(current_position - press_position) > INSPECT_CLICK_DRAG_THRESHOLD_PX:
                dragged = True
            yield

        if dragged or "release" not in str(getattr(event, "type", "")):
            return
        self._handle_viewer_click(pick_event)

    def _handle_viewer_click(self, event):
        """Run the existing transcript/cell inspection logic for a true click."""
        active_layer = getattr(getattr(self.viewer.layers, "selection", None), "active", None)
        if getattr(active_layer, "metadata", {}).get("hitl_seg_crops"):
            return
        if self._paired_session is not None:
            self._handle_paired_viewer_click(event)
            return
        if self.active_dataset is None:
            return
        if self._cell_group_picking:
            # "Pick cells for group" replaces inspection until it is turned off.
            self._toggle_cell_group_cell_at(event)
            return
        ds = self.active_dataset
        state = self._gene_inspector_states.get(str(ds).upper())

        # 1) A click landing on a transcript highlights that gene (existing).
        if state is not None:
            gene = self._pick_gene_from_event(state, event)
            if gene is not None:
                self._add_highlighted_gene(state, gene)
                return

        # 2) Inspect the selected cell-type source while any mask/fill is visible.
        if self._cell_inspector_pickable():
            picked = self._pick_cell_from_event(event)
            if picked is not None:
                self._add_cell_selection(ds, picked[0], picked[1])
                return

        # 3) A click in empty space only clears transcript-gene highlights; the
        #    selected cells stay highlighted so the user can pan/zoom freely.
        #    Cells are deselected only by closing the bottom window.
        if state is not None and state.highlighted_genes:
            self._clear_highlighted_genes(state)

    def _paired_pick_segmentation(self, platform: str) -> SegmentationProfile | None:
        session = self._paired_session
        registry = self._paired_registry
        if session is None or registry is None:
            return None
        profile = session.contract.profile(platform)
        selected = self._paired_segmentation_for_cell_type(platform, self._inspection_source(platform))
        if selected is None:
            return None
        layers = [registry.layer_for(LayerIdentity(platform, "segmentation", seg.logical_key))
                  for seg in profile.segmentations]
        layers.extend(registry.layer_for(LayerIdentity(platform, "cell_types", source.key))
                      for source in CELL_TYPE_SOURCES)
        loaded = [layer for layer in layers if layer is not None]
        return selected if not loaded or any(bool(layer.visible) for layer in loaded) else None

    def _replace_paired_selection_layer(self, platform: str) -> None:
        registry = self._paired_registry
        if registry is None:
            return
        identity = LayerIdentity(platform, "selection", "clicked-cells")
        selections = self._paired_selected_cells.get(platform, [])
        paths: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        for index, (_cell_id, geometry) in enumerate(selections):
            rgba = rgba_array(
                CELL_HIGHLIGHT_COLORS[index % len(CELL_HIGHLIGHT_COLORS)],
                alpha=1.0,
            )
            geometry_paths = self._polygon_to_napari_paths(geometry)
            paths.extend(geometry_paths)
            colors.extend([rgba] * len(geometry_paths))
        if not paths:
            if registry.layer_for(identity) is not None:
                registry.unload_layer(identity)
            return
        existing = registry.layer_for(identity)
        if existing is not None:
            existing.data = paths
            existing.edge_color = np.asarray(colors, dtype=float)
            existing.metadata["selected_cell_ids"] = [str(item[0]) for item in selections]
            return
        layer = napari.layers.Shapes(
            paths,
            shape_type="polygon",
            name="clicked cells",
            edge_color=np.asarray(colors, dtype=float),
            face_color="transparent",
            edge_width=max(
                CELL_BOUNDARY_FALLBACK_WIDTH_UM,
                float(self.args.shape_edge_width) * 2.0,
            ),
            opacity=1.0,
            metadata={"selected_cell_ids": [str(item[0]) for item in selections]},
        )
        with self._preserve_active_layer():
            registry.register_layer(identity, layer)

    def _paired_cell_panel_entry(
        self,
        platform: str,
        cell_id,
        geometry,
        color: str,
    ) -> dict:
        """Build a read-only summary panel for one paired cell selection."""
        entry = self._cell_selection_placeholder(
            platform,
            cell_id,
            geometry,
            color,
        )
        cache_key = (platform, normalize_cell_key(cell_id), *self._inspection_identity(platform))
        cached = getattr(self, "_paired_cell_payloads", {}).get(cache_key)
        if cached is not None:
            entry.update(cached)
            entry.update(self._cell_type_annotation_for_cell(platform, cell_id, load=False))
        entry["display_cell_id"] = f"{platform} · {cell_id}"
        return entry

    def _update_paired_cell_links(self, platform: str, panels: list[dict]) -> None:
        registry = self._paired_registry
        if registry is None:
            return
        identity = LayerIdentity(platform, "selection", "transcript-links")
        lines = []
        for panel in panels:
            centre = panel.get("centroid_yx")
            if centre is None:
                continue
            lines.extend(np.asarray([point, centre], dtype=float)
                         for point in panel.get("coords_yx", []))
        if not lines:
            if registry.layer_for(identity) is not None:
                registry.unload_layer(identity)
            return
        existing = registry.layer_for(identity)
        if existing is not None:
            existing.data = lines
            existing.edge_width = CELL_LINK_WIDTH
            existing.edge_color = "#ffffff"
            return
        layer = napari.layers.Shapes(
            lines, shape_type="line", name="cell transcript links",
            edge_color="#ffffff", edge_width=CELL_LINK_WIDTH,
            opacity=float(CELL_LINK_COLOR[3]))
        with self._preserve_active_layer():
            registry.register_layer(identity, layer)

    def _update_paired_cell_info_overlay(self) -> None:
        """Show both platforms' selected cells in the shared bottom dock."""
        self._refresh_umap_highlights()
        panels: list[dict] = []
        selections = self._paired_selected_cells
        count = max((len(values) for values in selections.values()), default=0)
        for index in range(count):
            color = CELL_HIGHLIGHT_COLORS[index % len(CELL_HIGHLIGHT_COLORS)]
            for platform in ("MERSCOPE", "XENIUM"):
                platform_selections = selections.get(platform, [])
                if index >= len(platform_selections):
                    continue
                cell_id, geometry = platform_selections[index]
                panels.append(
                    self._paired_cell_panel_entry(
                        platform,
                        cell_id,
                        geometry,
                        color,
                    )
                )
        for platform in ("MERSCOPE", "XENIUM"):
            self._update_paired_cell_links(platform, [panel for panel in panels
                if str(panel.get("display_cell_id", "")).startswith(platform + " · ")])
        if not panels:
            if self._cell_info_overlay is not None:
                self._cell_info_overlay.set_cells([])
            self._hide_cell_dock()
            return
        overlay = self._ensure_cell_info_overlay()
        if overlay is not None:
            overlay.set_cells(panels)
            self._show_cell_dock()
        for entry in panels:
            if entry.get("loading"):
                platform = str(entry["display_cell_id"]).split(" · ")[0]
                self._start_cell_selection_build(platform, entry["cell_id"], entry["geometry"], entry["color"])

    def _clear_paired_cell_selections(self) -> None:
        """Remove every paired selection layer and reset the shared cell dock."""
        self._paired_selected_cells = {"MERSCOPE": [], "XENIUM": []}
        self._paired_cell_payloads = {}
        if getattr(self, "_paired_session", None) is not None:
            self._cell_inspection_generation = getattr(self, "_cell_inspection_generation", 0) + 1
            self._cell_inspection_workers = {}
        registry = self._paired_registry
        if registry is not None:
            for key in list(registry.slot_keys):
                if key.role == "selection":
                    self._remove_paired_slot(key)
        if self._cell_info_overlay is not None:
            self._cell_info_overlay.set_cells([])
        self._hide_cell_dock()
        self._refresh_umap_highlights()

    def _handle_paired_viewer_click(self, event) -> None:
        """Select cells at the same aligned world coordinate in both datasets."""
        session = self._paired_session
        registry = self._paired_registry
        if session is None or registry is None:
            return
        picked_gene = None
        states = list(self._gene_states_for_control("PAIRED"))
        source_platform = registry.platform_for_viewbox(
            getattr(event, "viewbox", None)
        )
        if source_platform is not None:
            # In the grid, pick only from the pane that was actually clicked;
            # once identified, the same gene action is mirrored to both stores.
            pick_states = [
                state for state in states if state.dataset == source_platform
            ]
        else:
            # A stacked canvas has no platform-specific viewbox. Prefer the
            # selected platform layer, then probe the other store if needed.
            active_layer = getattr(
                getattr(self.viewer.layers, "selection", None),
                "active",
                None,
            )
            active_identity = layer_identity_from_layer(active_layer)
            if active_identity is not None:
                states.sort(
                    key=lambda state: state.dataset != active_identity.platform
                )
            pick_states = states
        for state in pick_states:
            picked_gene = self._pick_gene_from_event(state, event)
            if picked_gene is not None:
                break
        if picked_gene is not None:
            for state in states:
                if picked_gene in state.store.gene_offsets:
                    self._add_highlighted_gene(state, picked_gene)
            return
        world = self._event_world_xy(event)
        if world is None:
            return
        picked_labels: list[str] = []
        for platform in ("MERSCOPE", "XENIUM"):
            segmentation = self._paired_pick_segmentation(platform)
            if segmentation is None:
                continue
            try:
                picked = pick_cell_at_point(
                    session.sdata[platform].shapes[segmentation.shape_key],
                    world[0],
                    world[1],
                )
                if picked is None:
                    target = session.sdata[platform].shapes[segmentation.shape_key]
                    for other in session.contract.profile(platform).segmentations:
                        layer = registry.layer_for(LayerIdentity(platform, "segmentation", other.logical_key))
                        if layer is None or not bool(layer.visible):
                            continue
                        hit = pick_cell_at_point(session.sdata[platform].shapes[other.shape_key], *world)
                        if hit is not None:
                            picked = self._match_inspection_geometry(target, hit[1])
                            if picked is not None:
                                break
            except Exception as exc:
                log.debug("%s paired cell pick failed: %s", platform, exc)
                picked = None
            if picked is None:
                continue
            normalized = normalize_cell_key(picked[0])
            selections = self._paired_selected_cells.setdefault(platform, [])
            if not any(
                normalize_cell_key(cell_id) == normalized
                for cell_id, _geometry in selections
            ):
                selections.append((picked[0], picked[1]))
            self._replace_paired_selection_layer(platform)
            picked_labels.append(f"{platform} cell {picked[0]}")
        if picked_labels:
            self._remove_paired_anchor()
            self._update_paired_cell_info_overlay()
            self._set_status(
                "Selected at the same aligned coordinate: "
                + "; ".join(picked_labels)
            )
        else:
            for state in states:
                if state.highlighted_genes:
                    self._clear_highlighted_genes(state)

    # -- Cell groups: click Cellpose masks into named, exportable groups ----
    def _cell_group_store_key(self) -> str | None:
        """Store path owning the current groups (standalone datasets only)."""
        if self._paired_session is not None or self.active_dataset in (None, REGISTRATION_DATASET):
            return None
        cfg = self.datasets.get(self.active_dataset)
        return str(cfg.zarr_path) if cfg is not None else None

    def _cell_groups(self) -> list[CellGroup]:
        key = self._cell_group_store_key()
        return self._cell_groups_by_store.setdefault(key, []) if key is not None else []

    def _cell_group(self, name) -> CellGroup | None:
        return next((group for group in self._cell_groups() if group.name == name), None)

    def _active_cell_group(self) -> CellGroup | None:
        key = self._cell_group_store_key()
        return self._cell_group(self._active_cell_group_by_store.get(key)) if key is not None else None

    def _publish_cell_groups(self):
        """Enable the Cell groups tab for a standalone store and redraw its groups."""
        self._publish_hitl_crops()
        widget = self._cell_group_widget
        if self._cell_group_store_key() is None:
            self._cell_group_picking = False
            if widget is not None:
                widget.set_available(
                    False,
                    "Cell groups are available for standalone datasets only."
                    if self._paired_session is not None
                    else "Load a standalone dataset to group cells.",
                )
            return
        # Dataset activation clears every layer; restore this store's outlines.
        for group in self._cell_groups():
            self._redraw_cell_group_layer(group)
        if widget is not None:
            widget.set_available(True)
        self._publish_cell_group_list()

    def _publish_cell_group_list(self):
        widget = self._cell_group_widget
        if widget is None:
            return
        active = self._active_cell_group()
        widget.set_groups(
            [(group.name, group.color, len(group.cells)) for group in self._cell_groups()],
            active.name if active is not None else None,
        )
        widget.set_picking(self._cell_group_picking)

    def _cell_group_shapes(self):
        """The Cellpose GeoDataFrame, read from the store if not yet loaded."""
        sdata = self._active_sdata
        if sdata is None or self._cell_group_store_key() is None:
            return None
        if CELL_GROUP_SHAPE_KEY not in sdata.shapes:
            try:
                stored = self._read_shapes_from_store()
            except Exception as exc:
                log.warning("[%s] Could not read Cellpose shapes: %s", self.active_dataset, exc)
                return None
            if stored is None or CELL_GROUP_SHAPE_KEY not in stored.shapes:
                return None
            sdata.shapes[CELL_GROUP_SHAPE_KEY] = stored.shapes[CELL_GROUP_SHAPE_KEY]
        return sdata.shapes[CELL_GROUP_SHAPE_KEY]

    def set_cell_group_picking(self, active: bool):
        """Arm (or stop) click-to-group; while armed clicks do not inspect cells."""
        active = bool(active) and self._cell_group_store_key() is not None
        if active and self._cell_group_shapes() is None:
            self._set_status(
                f"{self.active_dataset} has no {CELL_GROUP_SHAPE_KEY} segmentation; cannot group cells."
            )
            active = False
        if active and self._umap_lasso_armed:
            self.set_umap_lasso_active(False)
        if active and self._active_cell_group() is None:
            self.add_cell_group()
        self._cell_group_picking = active
        if self._cell_group_widget is not None:
            self._cell_group_widget.set_picking(active)
        group = self._active_cell_group()
        if active and group is not None:
            self._set_status(
                f"Click Cellpose masks to add them to '{group.name}'; click a grouped cell again to remove it."
            )
        elif not active:
            self._set_status("Stopped picking cells for groups.")

    def add_cell_group(self, name: str | None = None) -> str | None:
        """Create a group (``Group N`` by default) and make it the active one."""
        key = self._cell_group_store_key()
        if key is None:
            return None
        groups = self._cell_groups()
        name = str(name or "").strip() or next_cell_group_name(group.name for group in groups)
        if self._cell_group(name) is not None:
            self._set_status(f"A cell group named '{name}' already exists.")
            return None
        groups.append(CellGroup(name=name, color=next_cell_group_color(groups)))
        self._active_cell_group_by_store[key] = name
        self._publish_cell_group_list()
        self._set_status(f"Created cell group '{name}'.")
        return name

    def rename_cell_group(self, old: str, new: str) -> bool:
        group = self._cell_group(old)
        new = str(new).strip()
        if group is None or not new or new == old:
            return False
        if self._cell_group(new) is not None:
            self._set_status(f"A cell group named '{new}' already exists.")
            self._publish_cell_group_list()
            return False
        layer = self._get_layer_by_name(cell_group_layer_name(old))
        group.name = new
        if layer is not None:
            layer.name = cell_group_layer_name(new)
        key = self._cell_group_store_key()
        if self._active_cell_group_by_store.get(key) == old:
            self._active_cell_group_by_store[key] = new
        self._publish_cell_group_list()
        self._set_status(f"Renamed cell group '{old}' to '{new}'.")
        return True

    def delete_cell_group(self, name: str) -> bool:
        group = self._cell_group(name)
        if group is None:
            return False
        groups = self._cell_groups()
        self._remove_layer_by_name(cell_group_layer_name(name))
        groups.remove(group)
        key = self._cell_group_store_key()
        if self._active_cell_group_by_store.get(key) == name:
            self._active_cell_group_by_store[key] = groups[-1].name if groups else None
        if not groups:
            self._cell_group_picking = False
        self._publish_cell_group_list()
        self._set_status(f"Deleted cell group '{name}'.")
        return True

    def clear_cell_group(self, name: str) -> bool:
        group = self._cell_group(name)
        if group is None:
            return False
        group.cells.clear()
        group.path_owners = []
        self._remove_layer_by_name(cell_group_layer_name(name))
        self._publish_cell_group_list()
        self._set_status(f"Cleared every cell from group '{name}'.")
        return True

    def set_active_cell_group(self, name: str):
        key = self._cell_group_store_key()
        if key is None or self._cell_group(name) is None:
            return
        self._active_cell_group_by_store[key] = name
        if self._cell_group_picking:
            self._set_status(f"Clicked cells now go to '{name}'.")

    def _toggle_cell_group_cell_at(self, event):
        if self._active_cell_group() is None:
            return
        gdf = self._cell_group_shapes()
        # Cells live in the source frame; undo any display rotation first.
        xy = self._lasso_dataset_xy(event)
        if gdf is None or xy is None:
            return
        try:
            picked = pick_cell_at_point(gdf, xy[0], xy[1])
        except Exception as exc:
            log.debug("Cell group pick failed: %s", exc)
            picked = None
        if picked is None:
            self._set_status("No Cellpose cell under the click.")
            return
        label_id = cell_id_to_int(picked[0])
        if label_id is None:
            self._set_status(f"Cellpose cell id {picked[0]!r} is not an integer label; cannot group it.")
            return
        self.toggle_cell_group_cell(label_id, picked[1])

    def toggle_cell_group_cell(self, label_id: int, geometry):
        """Add a cell to the active group, or remove it if already there.

        Groups overlap freely: membership of other groups is left untouched.
        """
        group = self._active_cell_group()
        if group is None:
            return
        label_id = int(label_id)
        if label_id in group.cells:
            self._remove_cell_group_cells(group, [label_id])
            message = f"Removed Cellpose cell {label_id} from '{group.name}'"
        else:
            group.cells[label_id] = geometry
            self._append_cell_group_paths(group, label_id, geometry)
            message = f"Added Cellpose cell {label_id} to '{group.name}'"
            others = [
                other.name for other in self._cell_groups()
                if other is not group and label_id in other.cells
            ]
            if others:
                message += " (also in " + ", ".join(f"'{name}'" for name in others) + ")"
        self._publish_cell_group_list()
        self._set_status(f"{message}: {len(group.cells)} cell(s).")

    def _redraw_cell_group_layer(self, group: CellGroup):
        """Rebuild a group's outline layer from its cells, keeping its visibility."""
        name = cell_group_layer_name(group.name)
        old = self._get_layer_by_name(name)
        visible = bool(getattr(old, "visible", True)) if old is not None else True
        self._remove_layer_by_name(name)
        group.path_owners = []
        paths: list[np.ndarray] = []
        for label_id, geometry in group.cells.items():
            cell_paths = self._polygon_to_napari_paths(geometry)
            paths.extend(cell_paths)
            group.path_owners.extend([label_id] * len(cell_paths))
        if not paths:
            return None
        return self.viewer.add_shapes(
            paths,
            shape_type="polygon",
            name=name,
            edge_color=group.color,
            face_color="transparent",
            edge_width=self._mask_highlight_edge_width(),
            opacity=1.0,
            visible=visible,
        )

    def _cell_group_layer_in_sync(self, group: CellGroup):
        """The group's layer if it still mirrors ``path_owners`` (else None)."""
        layer = self._get_layer_by_name(cell_group_layer_name(group.name))
        if layer is None or len(layer.data) != len(group.path_owners):
            return None
        return layer

    def _append_cell_group_paths(self, group: CellGroup, label_id: int, geometry):
        layer = self._cell_group_layer_in_sync(group)
        if layer is None:
            # First cell, or the layer was deleted/edited in napari.
            self._redraw_cell_group_layer(group)
            return
        paths = self._polygon_to_napari_paths(geometry)
        if not paths:
            return
        layer.add_polygons(
            paths,
            edge_color=group.color,
            face_color="transparent",
            edge_width=self._mask_highlight_edge_width(),
        )
        group.path_owners.extend([label_id] * len(paths))

    def _remove_cell_group_cells(self, group: CellGroup, label_ids):
        ids = {int(label_id) for label_id in label_ids}
        for label_id in ids:
            group.cells.pop(label_id, None)
        layer = self._cell_group_layer_in_sync(group)
        if layer is None or not group.cells:
            self._redraw_cell_group_layer(group)
            return
        indices = {i for i, owner in enumerate(group.path_owners) if owner in ids}
        if not indices:
            return
        layer.selected_data = indices
        layer.remove_selected()
        group.path_owners = [owner for owner in group.path_owners if owner not in ids]

    def export_cell_groups(self, path) -> pd.DataFrame | None:
        """Write one CSV row per grouped cell with its stored Cellpose statistics."""
        groups = [group for group in self._cell_groups() if group.cells]
        if not groups:
            self._set_status("No grouped cells to export.")
            return None
        cfg = self.datasets[self.active_dataset]
        label_ids = list(dict.fromkeys(label_id for group in groups for label_id in group.cells))
        statistics = None
        note = ""
        if cellpose_quantification_table_available(cfg.zarr_path):
            try:
                statistics = cellpose_statistics_for_labels(cfg.zarr_path, label_ids)
            except Exception as exc:
                log.warning("[%s] Could not read Cellpose statistics: %s", self.active_dataset, exc)
                note = f" Statistics unavailable: {exc}"
        else:
            note = f" No {CELLPOSE_QUANTIFICATION_TABLE_KEY} in this store; exported ids and geometry only."
        if statistics is not None:
            unmatched = int(statistics.isna().all(axis=1).sum())
            if unmatched:
                note = f" {unmatched} cell(s) have no row in {CELLPOSE_QUANTIFICATION_TABLE_KEY}."
        table = cell_group_table(
            groups,
            dataset=self.active_dataset,
            store=str(cfg.zarr_path),
            statistics=statistics,
        )
        try:
            table.to_csv(path, index=False)
        except OSError as exc:
            self._set_status(f"Could not write {path}: {exc}")
            return None
        self._set_status(
            f"Exported {len(table)} cell(s) in {len(groups)} group(s) to {path}.{note}"
        )
        return table

    def load_cell_groups(self, path) -> int:
        """Merge groups from an exported CSV into this store's groups."""
        if self._cell_group_store_key() is None:
            return 0
        try:
            loaded = read_cell_groups_csv(path)
        except Exception as exc:
            self._set_status(f"Could not load cell groups from {path}: {exc}")
            return 0
        gdf = self._cell_group_shapes()
        if gdf is None:
            self._set_status(
                f"{self.active_dataset} has no {CELL_GROUP_SHAPE_KEY} segmentation; cannot load cell groups."
            )
            return 0
        numeric_ids = pd.to_numeric(pd.Series(np.asarray(gdf.index)), errors="coerce")
        position_of_id = pd.Series(np.arange(len(gdf)), index=numeric_ids.to_numpy())
        position_of_id = position_of_id[position_of_id.index.notna()]
        position_of_id = position_of_id[~position_of_id.index.duplicated()]
        geometries = gdf.geometry
        groups = self._cell_groups()
        added = missing = 0
        for name, label_ids in loaded:
            group = self._cell_group(name)
            if group is None:
                group = CellGroup(name=name, color=next_cell_group_color(groups))
                groups.append(group)
            for label_id in label_ids:
                position = position_of_id.get(label_id)
                if position is None:
                    missing += 1
                    continue
                group.cells[label_id] = geometries.iloc[int(position)]
                added += 1
        for group in groups:
            self._redraw_cell_group_layer(group)
        key = self._cell_group_store_key()
        if loaded and self._active_cell_group() is None:
            self._active_cell_group_by_store[key] = loaded[0][0]
        self._publish_cell_group_list()
        message = f"Loaded {added} cell(s) into {len(loaded)} group(s) from {Path(path).name}."
        if missing:
            message += f" {missing} label id(s) are not {CELL_GROUP_SHAPE_KEY} cells in this store."
        self._set_status(message)
        return added

    # -- Cell inspector: click a mask to summarise its cell -----------------
    def _event_world_xy(self, event) -> tuple[float, float] | None:
        """Return the click's global ``(x_um, y_um)``, or None."""
        position = getattr(event, "position", None)
        if position is None:
            return None
        try:
            coords = np.asarray(position, dtype=float).ravel()
        except Exception:
            return None
        if coords.size < 2:
            return None
        y_um, x_um = float(coords[-2]), float(coords[-1])
        return x_um, y_um

    def _inspection_source(self, ds: str) -> str:
        state = getattr(self, "_cell_type_states", {}).get(str(ds).upper())
        if state is not None:
            return state.segmentation
        if self._transcript_source_key(ds) != "native":
            return self._transcript_source_key(ds)
        cfg = (getattr(self, "datasets", None) or {}).get(str(ds).upper())
        return self._default_cell_type_source(getattr(cfg, "zarr_path", None)) or "proseg"

    def _inspection_identity(self, ds: str) -> tuple[str, str]:
        source = self._inspection_source(ds)
        metadata = self._transcript_source_metadata(ds, source)
        return source, str(metadata.get("analysis_id", "")) if metadata else ""

    def _inspection_sdata(self, ds: str):
        if self._paired_session is not None:
            return self._paired_session.sdata[str(ds).upper()]
        return self._active_sdata

    def _inspection_shape(self, ds: str) -> str | None:
        source = self._inspection_source(ds)
        if getattr(self, "_paired_session", None) is not None:
            segmentation = self._paired_segmentation_for_cell_type(ds, source)
            return segmentation.shape_key if segmentation is not None else None
        sdata = self._inspection_sdata(ds)
        spec = cell_type_source(source)
        metadata = self._transcript_source_metadata(ds, source)
        if spec is not None and spec.method == "pciseq":
            return str(metadata["shape"]) if metadata else None
        keys = getattr(sdata, "shapes", {})
        return next((key for key in (spec.mask_shape_keys if spec else ()) if key in keys), None)

    def _cell_inspector_shape_key(self) -> str | None:
        """Resolve the Cell type labels mask, with a legacy ProSeg fallback."""
        if self._active_sdata is None:
            return None
        ds = getattr(self, "active_dataset", None)
        if ds is not None:
            shape = self._inspection_shape(ds)
            if shape is not None:
                return shape
            spec = cell_type_source(self._inspection_source(ds))
            if spec is not None and spec.method == "pciseq":
                return None
        try:
            shape_keys = [str(k) for k in self._active_sdata.shapes.keys()]
        except Exception:
            return None
        if not shape_keys:
            return None
        spec = self._dataset_platform_spec(ds)
        preference = (
            spec.inspector_shape_preference if spec is not None else CELL_INSPECTOR_SHAPE_PREFERENCE
        )
        exact = spec.original_cell_shape_key if spec is not None else None
        for preferred in preference:
            # A platform listing its original cell mask by name (Atera) resolves
            # it exactly, not by the 'cell' substring.
            if preferred == exact and exact in shape_keys:
                return exact
            for key in shape_keys:
                if preferred in key.lower():
                    return key
        return shape_keys[0]

    def _cell_inspector_layer(self):
        """Return the boundary layer for the selected cell-type mask."""
        shape_key = self._cell_inspector_shape_key()
        if shape_key is None or self.active_dataset is None:
            return None
        ds = str(self.active_dataset).upper()
        try:
            label_key = self._label_key_for_shape_key(shape_key)
        except Exception:
            label_key = f"{shape_key}_labels"
        try:
            seg_type = self._segmentation_layer_type()
        except Exception:
            seg_type = "labels"
        for name in (
            make_layer_name(ds, "labels", label_key),
            make_layer_name(ds, "labels", shape_key),
            make_layer_name(ds, seg_type, shape_key),
        ):
            layer = self._get_layer_by_name(name)
            if layer is not None:
                return layer
        return None

    def _cell_inspector_pickable(self) -> bool:
        """Any visible segmentation or cell-type fill permits inspection."""
        ds = str(self.active_dataset).upper()
        layers = [layer for layer in self.viewer.layers
                  if str(getattr(layer, "name", "")).startswith((
                      layer_name_prefix(ds, "labels"),
                      layer_name_prefix(ds, "shapes"),
                      layer_name_prefix(ds, "cell_types")))]
        return not layers or any(bool(getattr(layer, "visible", True)) for layer in layers)

    def _on_segmentation_visibility_changed(self, _event=None):
        """Clear highlighted cells when the gating segmentation layer is hidden."""
        if self._paired_session is not None:
            source = getattr(_event, "source", None)
            identity = layer_identity_from_layer(source)
            if (
                identity is not None
                and identity.role == "segmentation"
                and not bool(getattr(source, "visible", True))
                and self._paired_pick_segmentation(identity.platform) is None
                and any(self._paired_selected_cells.values())
            ):
                self._clear_paired_cell_selections()
            return
        layer = self._cell_inspector_layer()
        if not self._cell_inspector_pickable():
            if any(self._selected_cells.values()):
                self._clear_all_cell_selections()

    def _pick_cell_from_event(self, event):
        """Return ``(cell_id, geometry)`` for the mask under the click, or None."""
        world = self._event_world_xy(event)
        if world is None:
            return None
        shape_key = self._cell_inspector_shape_key()
        if shape_key is None:
            return None
        try:
            gdf = self._active_sdata.shapes[shape_key]
            picked = pick_cell_at_point(gdf, world[0], world[1])
            if picked is not None:
                return picked
            # Clicking the protruding part of another visible mask still selects
            # its corresponding cell in the chosen annotation segmentation.
            for key, other in self._active_sdata.shapes.items():
                if str(key) == shape_key:
                    continue
                names = (make_layer_name(self.active_dataset, "labels", self._label_key_for_shape_key(str(key))),
                         make_layer_name(self.active_dataset, self._segmentation_layer_type(), str(key)))
                if not any((layer := self._get_layer_by_name(name)) is not None
                           and bool(layer.visible) for name in names):
                    continue
                hit = pick_cell_at_point(other, *world)
                if hit is not None:
                    join = self._nucleus_cell_join_key(str(key), shape_key)
                    if join is not None and join in getattr(other, "columns", ()):
                        # A nucleus names its cell explicitly; never guess by overlap.
                        return self._cell_for_nucleus_hit(gdf, other, hit[0], join)
                    return self._match_inspection_geometry(gdf, hit[1])
            return None
        except Exception as exc:
            log.debug("Cell pick failed: %s", exc)
            return None

    def _nucleus_cell_join_key(self, nucleus_shape_key: str, cell_shape_key: str) -> str | None:
        """Column of ``nucleus_shape_key`` naming its cell in ``cell_shape_key``, or None.

        Read from the store's ``merxen_schema`` (a segmentation registered on
        the nucleus shape with a ``cell_key``, whose parent ``<name>`` minus the
        ``_nucleus`` suffix is registered on ``cell_shape_key``), else from the
        platform spec's original nucleus/cell pair.
        """
        schema = getattr(self._active_sdata, "attrs", {}).get("merxen_schema", {})
        segmentations = schema.get("segmentations") if isinstance(schema, dict) else None
        if isinstance(segmentations, dict):
            for name, entry in segmentations.items():
                if not isinstance(entry, dict) or entry.get("shape") != str(nucleus_shape_key):
                    continue
                cell_key = entry.get("cell_key")
                if not isinstance(cell_key, str) or not cell_key:
                    continue
                parent = segmentations.get(str(name).removesuffix("_nucleus"))
                if isinstance(parent, dict) and parent.get("shape") == str(cell_shape_key):
                    return cell_key
        spec = self._dataset_platform_spec(getattr(self, "active_dataset", None))
        if (
            spec is not None
            and spec.nucleus_cell_join_key
            and spec.original_nucleus_shape_key == str(nucleus_shape_key)
            and spec.original_cell_shape_key == str(cell_shape_key)
        ):
            return spec.nucleus_cell_join_key
        return None

    def _cell_for_nucleus_hit(self, cells_gdf, nuclei_gdf, nucleus_id, join: str):
        """``(cell id, geometry)`` of the cell a clicked nucleus names, or None."""
        try:
            value = nuclei_gdf.loc[nucleus_id, join]
        except Exception:
            return None
        if isinstance(value, pd.Series):
            value = value.iloc[0] if len(value) else None
        cell_id = cell_id_to_int(value) if value is not None and not pd.isna(value) else None
        if cell_id is None or cell_id <= 0:
            return None  # a nucleus with no cell selects nothing
        return self._shape_for_cell_id(cells_gdf, cell_id)

    def _cell_inspector_annotation_source(
        self, state: CellTypeOverlayState
    ) -> str | None:
        """Use the source selected in the Cell type labels tab."""
        return state.segmentation

    @staticmethod
    def _unannotated_cell_type_fields() -> dict[str, object]:
        neutral = (0.6, 0.64, 0.7, 1.0)
        return {
            "broad_cell_type": "Unannotated",
            "fine_cell_type": "Unannotated",
            "broad_cell_type_rgba": neutral,
            "fine_cell_type_rgba": neutral,
            "selected_cell_type": None,
            "selected_cell_type_rgba": neutral,
        }

    def _cell_type_annotation_for_cell(
        self, dataset_name: str, cell_id, *, load: bool = False
    ) -> dict[str, object]:
        """Return broad/fine labels and their Cell type panel palette colours."""
        ds = str(dataset_name).upper()
        state = self._cell_type_states.get(ds)
        if state is None:
            state = self._cell_type_state(ds)
        segmentation = self._cell_inspector_annotation_source(state)
        if segmentation is None:
            return self._unannotated_cell_type_fields()
        if load:
            self._load_cell_type_data(state, segmentation)
        assignments = state.assignments.get(segmentation)
        schemes = state.schemes.get(segmentation)
        if assignments is None or schemes is None:
            return self._unannotated_cell_type_fields()
        if getattr(cell_type_source(segmentation), "method", "") == "pciseq":
            metadata = self._transcript_source_metadata(ds, segmentation)
            if metadata is None or getattr(assignments, "analysis_id", "") != metadata["analysis_id"]:
                return self._unannotated_cell_type_fields()

        lookup = state.annotation_lookup.get(segmentation)
        if lookup is None:
            lookup = {
                normalize_cell_key(cid): (str(broad), str(fine), row)
                for row, (cid, broad, fine) in enumerate(zip(
                    np.asarray(assignments.cell_ids).tolist(),
                    np.asarray(assignments.broad).tolist(),
                    np.asarray(assignments.fine).tolist(),
                ))
            }
            state.annotation_lookup[segmentation] = lookup
        labels = lookup.get(normalize_cell_key(cell_id))
        if labels is None:
            return self._unannotated_cell_type_fields()
        broad, fine = labels[:2]
        neutral = (0.6, 0.64, 0.7, 1.0)
        broad_scheme = schemes.get("broad", schemes.get("ct_broad", schemes.get("pciseq")))
        fine_scheme = schemes.get("fine", schemes.get("ct_final", schemes.get("pciseq")))
        result = {
            "broad_cell_type": broad if broad != "None" else "Unannotated",
            "fine_cell_type": fine if fine != "None" else "Unannotated",
            "broad_cell_type_rgba": broad_scheme.colors.get(broad, neutral) if broad_scheme else neutral,
            "fine_cell_type_rgba": fine_scheme.colors.get(fine, neutral) if fine_scheme else neutral,
        }
        row = labels[2] if len(labels) > 2 else None
        if row is not None and getattr(assignments, "prediction_metadata", None):
            result["bootstrap_predictions"] = assignments.predictions_for_cell(row)
        result["selected_cell_type"] = None
        result["selected_cell_type_rgba"] = result["fine_cell_type_rgba"]
        selected_scheme = schemes.get(state.kind)
        if selected_scheme is not None and state.kind not in ("broad", "fine"):
            values = assignments.labels_for(state.kind)
            if values is not None:
                selected_label = str(values[labels[2]])
                result["selected_cell_type"] = selected_label
                result["selected_cell_type_rgba"] = selected_scheme.colors.get(selected_label, neutral)
        if getattr(cell_type_source(segmentation), "method", "") == "pciseq":
            result["annotation_method"] = "pciseq"
            row = labels[2] if len(labels) > 2 else None
            if row is not None:
                probabilities = getattr(assignments, "probabilities", None)
                statuses = getattr(assignments, "statuses", None)
                result["pciseq_probability"] = float(probabilities[row]) if probabilities is not None else None
                result["pciseq_status"] = str(statuses[row]) if statuses is not None else None
        return result

    def _refresh_cell_selection_annotations(self, dataset_name: str):
        """Refresh existing inspector panels after background annotation load."""
        if self._paired_session is not None:
            if any(self._paired_selected_cells.values()):
                self._update_paired_cell_info_overlay()
            return
        ds = str(dataset_name).upper()
        entries = self._selected_cells.get(ds, [])
        changed = False
        for entry in entries:
            annotation = self._cell_type_annotation_for_cell(
                ds, entry.get("cell_id"), load=False
            )
            for key, value in annotation.items():
                if entry.get(key) != value:
                    entry[key] = value
                    changed = True
        if changed and self.active_dataset == ds:
            self._rebuild_cell_highlights(ds)

    def _empty_cell_transcript_index(self) -> CellTranscriptIndex:
        return CellTranscriptIndex.empty()

    def _get_cell_transcript_index(self, ds: str) -> CellTranscriptIndex:
        """Return an index only for the selected assignment generation."""
        key = str(ds).upper()
        saved = getattr(self, "_cell_transcript_index_sources", {}).get(key, ("native", ""))
        identity = self._transcript_source_identity(key)
        if saved != identity or (identity[0] != "native" and not identity[1]):
            return self._empty_cell_transcript_index()
        cached = self._cell_transcript_index.get(key)
        return cached if cached is not None else self._empty_cell_transcript_index()

    def _cache_cell_transcript_index(self, ds: str, index: CellTranscriptIndex,
                                   identity: tuple[str, str] | None = None):
        key = str(ds).upper()
        self._cell_transcript_index[key] = index
        if not hasattr(self, "_cell_transcript_index_sources"):
            self._cell_transcript_index_sources = {}
        self._cell_transcript_index_sources[key] = identity if identity is not None else self._transcript_source_identity(key)

    def _invalidate_cell_inspection(self, ds: str | None = None):
        """Drop cached cell index(es) and clear highlighted cells."""
        self._cell_inspection_generation += 1
        if ds is None:
            self._inspection_indexes = {}
        else:
            self._inspection_indexes = {key: value for key, value in
                getattr(self, "_inspection_indexes", {}).items() if key[0] != str(ds).upper()}
        for worker in list(self._cell_inspection_workers.values()):
            try:
                worker.quit()
            except Exception:
                pass
        self._cell_inspection_workers.clear()
        if ds is None:
            self._cell_transcript_index.clear()
            self._cell_transcript_index_sources = {}
            self._cell_intensity_cache.clear()
            self._clear_all_cell_selections()
            return
        ds_key = str(ds).upper()
        self._cell_transcript_index.pop(ds_key, None)
        getattr(self, "_cell_transcript_index_sources", {}).pop(ds_key, None)
        self._cell_intensity_cache = {
            key: value for key, value in self._cell_intensity_cache.items() if key[0] != ds_key
        }
        if self._selected_cells.pop(ds_key, None) is not None:
            self._rebuild_cell_highlights(ds)

    def _cell_image_specs(self) -> list[tuple[str, object, np.ndarray]]:
        """Capture immutable-enough image inputs on the GUI thread."""
        specs: list[tuple[str, object, np.ndarray]] = []
        for layer in list(self.viewer.layers):
            name = str(getattr(layer, "name", ""))
            if not name.startswith("Image | "):
                continue
            matrix = self._image_layer_affine_matrix(layer)
            if matrix is None:
                continue
            data = getattr(layer, "data", None)
            if isinstance(data, (list, tuple)):
                data = data[0] if data else None
            if data is not None:
                specs.append((name, data, np.asarray(matrix, dtype=float).copy()))
        return specs

    @staticmethod
    def _cell_intensity_cache_key(ds: str, cell_id, image_specs) -> tuple:
        return (
            str(ds).upper(),
            normalize_cell_key(cell_id),
            tuple((name, id(data), matrix.tobytes()) for name, data, matrix in image_specs),
        )

    @staticmethod
    def _match_inspection_geometry(gdf, geometry):
        """Match masks by greatest positive overlap, never by unrelated row IDs."""
        try:
            positions = gdf.sindex.query(geometry, predicate="intersects")
            candidates = gdf.iloc[positions]
            if len(candidates) == 0:
                return None
            areas = candidates.geometry.intersection(geometry).area.to_numpy()
            row = int(np.argmax(areas))
            return (candidates.index[row], candidates.geometry.iloc[row]) if areas[row] > 0 else None
        except Exception as exc:
            log.debug("Mask correspondence failed: %s", exc)
            return None

    # -- lazy-platform (ATERA) cell queries -----------------------------

    def _lazy_cell_reader(self, ds: str):
        """``(engine, cell_tiles)`` for per-cell reads of a lazy platform.

        The gene inspector's engine and overview map when transcripts are
        loaded; otherwise an engine opened once per store (its index and
        footers only) with the cached cell -> tile map, if any.
        """
        key = str(ds).upper()
        state = getattr(self, "_gene_inspector_states", {}).get(key)
        ctx = getattr(state, "atera", None) if state is not None else None
        if ctx is not None and getattr(ctx, "engine", None) is not None:
            return ctx.engine, getattr(getattr(ctx, "overview", None), "cell_tiles", None)
        cfg = (getattr(self, "datasets", None) or {}).get(key)
        path = getattr(cfg, "zarr_path", None)
        if path is None:
            return None, None
        engines = self.__dict__.setdefault("_lazy_cell_engines", {})
        cached = engines.get(key)
        if cached is None or cached[0] != str(path):
            engine = AteraTranscriptEngine.open(path, self._atera_points_key())
            cell_tiles = load_atera_cell_tiles(engine.index) if engine is not None else None
            cached = (str(path), engine, cell_tiles)
            engines[key] = cached
        return cached[1], cached[2]

    def _lazy_cell_segmentation(self, ds: str) -> dict:
        """The inspected segmentation of a lazy platform: its ``shape``,
        ``assignment_column`` (``None``: no per-transcript ids, e.g. in-mask
        counts) and count ``table``.

        Clicked cell ids belong to the inspected segmentation, so the per-cell
        read and the count table must use that segmentation's ids, never the
        original ones: a MOSAIK cell sharing a number with an original cell is a
        different cell elsewhere in the tissue.
        """
        key = str(ds).upper()
        spec = self._dataset_platform_spec(key)
        original_shape = getattr(spec, "original_cell_shape_key", None)
        source = self._inspection_source(key)
        cfg = (getattr(self, "datasets", None) or {}).get(key)
        path = getattr(cfg, "zarr_path", None)
        cache = self.__dict__.setdefault("_lazy_cell_segmentations", {})
        cache_key = (key, str(path), source)
        if cache_key in cache:
            return cache[cache_key]
        result = {
            "source": source, "shape": None, "assignment_column": None,
            "background_column": None, "table": None, "failed": False,
        }
        if path is None:
            return result
        try:
            # Read from the store itself (as the inspector's shape lookup does
            # from the session), so a click never touches the points.
            root = open_zarr_group_unconsolidated(path)
            schema = dict(root.attrs).get("merxen_schema") or {}
            segmentations = schema.get("segmentations") or {}
            present = set(root["shapes"].group_keys()) if "shapes" in root else set()
            spec_source = cell_type_source(source)
            shape = next((k for k in (spec_source.mask_shape_keys if spec_source else ()) if k in present), None)
            entry = segmentations.get(source)
            if isinstance(entry, dict) and entry.get("shape") in present and (
                    shape is None or entry.get("shape") == shape):
                shape = str(entry["shape"])
            else:
                entry = next((e for e in segmentations.values()
                              if isinstance(e, dict) and shape is not None and e.get("shape") == shape), {})
            if shape is None:
                cache[cache_key] = result
                return result
            tables = root["tables"] if "tables" in root else None
            table = str(entry["table"]) if entry.get("table") else None
            if table is not None and (tables is None or table not in tables):
                table = None
            if table is None and tables is not None:
                for name in sorted(tables.group_keys()):
                    attrs = dict(tables[name].attrs)
                    if attrs.get("region") == shape and "X" in tables[name]:
                        table = str(name)
                        break
            assignment = entry.get("assignment_column")
            if assignment is None and not entry and shape == original_shape:
                assignment = ATERA_ASSIGNMENT_COLUMN
            if source == "proseg_mask":
                # In-mask counts are the mask's measured points, not ProSeg's
                # ids, and the store has no in-mask count table to show.
                assignment, table = None, None
            background = entry.get("background_column") if assignment else None
            result.update(
                shape=shape,
                assignment_column=str(assignment) if assignment else None,
                background_column=str(background) if background else None,
                table=table,
            )
        except Exception as exc:
            # Not cached: a transient read error (a store being rewritten) must
            # not switch the exact transcript read off for the whole session.
            log.warning("[%s] Could not resolve the inspected segmentation for %s: %s", ds, source, exc)
            result["failed"] = True
            if source == "original":
                # Main's behaviour: the original cells' own column (and cell ->
                # tile map). Another source must not borrow it, as its ids name
                # different original cells.
                result.update(shape=original_shape, assignment_column=ATERA_ASSIGNMENT_COLUMN)
            return result
        cache[cache_key] = result
        return result

    def _lazy_cell_no_transcripts_note(self, ds: str) -> str:
        """Why a lazy-platform click has no exact transcripts, by what is shown."""
        segmentation = self._lazy_cell_segmentation(ds)
        if segmentation["assignment_column"] is not None:
            return ("Assigned transcripts are unavailable (no validated points index); "
                    "showing the table counts.")
        if segmentation["failed"]:
            return "The inspected segmentation could not be read from the store; no counts are shown."
        if segmentation["table"] is not None:
            return "This segmentation has no per-transcript cell ids; showing the table counts."
        return "This segmentation has no per-transcript cell ids or count table; no counts are shown."

    def _lazy_cell_counts_table(self, ds: str) -> str | None:
        """The table whose ``X`` holds the inspected cells' gene counts."""
        return self._lazy_cell_segmentation(ds)["table"]

    def _lazy_cell_table_counts(self, ds: str, cell_id):
        """One cell's gene counts from the count table (about 10 ms), or ``None``."""
        table = self._lazy_cell_counts_table(ds)
        cfg = (getattr(self, "datasets", None) or {}).get(str(ds).upper())
        if table is None or getattr(cfg, "zarr_path", None) is None:
            return None
        try:
            return table_cell_gene_counts(cfg.zarr_path, table, cell_id)
        except Exception as exc:
            log.warning("[%s] Could not read cell %s from %s: %s", ds, cell_id, table, exc)
            return None

    def _lazy_cell_table_control_total(self, ds: str, cell_id) -> int | None:
        """Control total from the count table's obs, for ProSeg-style branches.

        Only for a segmentation whose own column is not the original one (the
        original read sees its control rows) and whose table carries the control
        count columns; ``None`` otherwise.
        """
        segmentation = self._lazy_cell_segmentation(ds)
        table = segmentation["table"]
        cfg = (getattr(self, "datasets", None) or {}).get(str(ds).upper())
        path = getattr(cfg, "zarr_path", None)
        if table is None or path is None or segmentation["assignment_column"] in (None, ATERA_ASSIGNMENT_COLUMN):
            return None
        try:
            return table_cell_control_total(path, table, cell_id)
        except Exception as exc:
            log.warning("[%s] Could not read control counts of cell %s from %s: %s", ds, cell_id, table, exc)
            return None

    def _lazy_cell_transcript_index(self, ds: str, cell_id, geometry) -> CellTranscriptIndex | None:
        """The cell's assigned transcripts, exactly, without a store scan.

        The ids are the inspected segmentation's (its own assignment column).
        ``None`` when the exact read is unavailable (no assignment column for
        that segmentation, no validated points index, no cell -> tile map and
        no geometry, or the files changed on disk).
        """
        segmentation = self._lazy_cell_segmentation(ds)
        column = segmentation["assignment_column"]
        if column is None:
            return None
        cache_key = (str(ds).upper(), segmentation["source"], column, normalize_cell_key(cell_id))
        if not hasattr(self, "_inspection_indexes"):
            self._inspection_indexes = {}
        if cache_key in self._inspection_indexes:
            return self._inspection_indexes[cache_key]
        engine, cell_tiles = self._lazy_cell_reader(ds)
        if engine is None:
            return None
        bounds = None
        if geometry is not None:
            try:
                bounds = tuple(float(v) for v in geometry.bounds)
            except Exception:
                bounds = None
        index = indexed_cell_transcripts(
            engine, cell_id, bounds, cell_tiles=cell_tiles, assignment_column=column,
            background_column=segmentation["background_column"])
        if index is not None:
            self._inspection_indexes[cache_key] = index
        return index

    @staticmethod
    def _cell_gene_row(gene: str, count: int, gene_visuals) -> dict:
        visual = gene_visuals.get(gene) if gene_visuals else None
        if visual is not None:
            rgba = tuple(visual.rgba)
            symbol = str(visual.symbol)
        else:
            rgba, symbol = (0.6, 0.6, 0.6, 1.0), "disc"
        return {
            "gene": gene,
            "count": int(count),
            "rgba": rgba,
            "glyph": GENE_STATUS_SYMBOL_GLYPHS.get(symbol, "●"),
        }

    def _lazy_cell_table_display(
        self, ds: str, cell_id, geometry, color: str, *, gene_visuals=None, image_specs=None,
    ) -> dict:
        """Worker: the first paint of a lazy-platform cell from its table counts.

        Only the count-table row is read (about 10 ms warm); the image
        statistics and the stored annotation follow with the exact read.
        """
        key = str(ds).upper()
        counts = self._lazy_cell_table_counts(key, cell_id)
        ranked = counts.ranked() if counts is not None else []
        if gene_visuals is None:
            gene_visuals = assign_gene_visuals(sorted(g for g, _c in ranked))
        payload = self._cell_selection_placeholder(key, cell_id, geometry, color)
        payload.update(
            loading=False,
            intensities_loading=True,
            gene_rows=[self._cell_gene_row(g, c, gene_visuals) for g, c in ranked],
            total=0 if counts is None else counts.total,
            total_label="Gene transcripts (table)",
            coords_yx=np.empty((0, 2), dtype=float),
            transcripts_loading=True,
            transcript_source="table",
            wta_caps=True,
        )
        if counts is None:
            payload["transcript_note"] = "This cell has no row in the count table."
        return payload

    def _cell_selection_common(self, ds: str, cell_id, geometry, color: str, image_specs) -> dict:
        key = str(ds).upper()
        try:
            centroid = geometry.centroid
            centroid_yx = (float(centroid.y), float(centroid.x))
        except Exception:
            centroid_yx = None
        try:
            area_um2 = float(geometry.area)
        except Exception:
            area_um2 = None
        specs = self._cell_image_specs() if image_specs is None else list(image_specs)
        cache_key = self._cell_intensity_cache_key(key, cell_id, specs)
        cache_key = (*cache_key, *self._inspection_identity(ds))
        intensity_result = self._cell_intensity_cache.get(cache_key)
        if intensity_result is None:
            intensity_result = self._inspection_intensities(ds, cell_id, geometry, specs)
            self._cell_intensity_cache[cache_key] = intensity_result
        intensities, cellpose_id = intensity_result
        annotation = self._cell_type_annotation_for_cell(key, cell_id, load=True)
        source_label = self._intensity_cell_label(key) if cellpose_id is not None else None
        return {
            "cell_id": cell_id,
            "geometry": geometry,
            "color": str(color),
            "paths": self._polygon_to_napari_paths(geometry),
            "centroid_yx": centroid_yx,
            "area": area_um2,
            "intensities": intensities,
            "cellpose_cell_id": cellpose_id,
            "intensity_cell_label": source_label,
            "intensities_failed": False,
            "loading": False,
            **annotation,
        }

    def _intensity_cell_label(self, ds: str) -> str:
        """Summary label of the cell whose stored means are shown.

        ``Cellpose cell`` for the MOSAIK Cellpose table (and every paired
        view). Otherwise it names the mask the means were measured on, which
        is the same rule :meth:`_inspection_intensities` uses to pick the
        table: a standalone store without the Cellpose table but with another
        ``mask_image_quantification`` (Atera, or a Xenium/MERSCOPE store
        quantified only on its vendor mask) has its means read from that
        table, so they are labelled ``<Platform> cell`` rather than claiming
        a Cellpose match. Deliberately platform-agnostic: gating it on the
        platform would mislabel those vendor-mask means as Cellpose.
        """
        if self._paired_session is None:
            quantification = self._dataset_quantification(ds)
            if quantification is not None and not quantification.is_cellpose:
                spec = self._dataset_platform_spec(ds)
                name = spec.display_name if spec is not None else quantification.shape_key
                return f"{name} cell"
        return "Cellpose cell"

    def _lazy_cell_selection_display(
        self, ds: str, cell_id, geometry, color: str, *, gene_visuals=None, image_specs=None,
        control_genes=None,
    ) -> dict:
        """Worker: a lazy-platform cell from its exact assigned transcripts.

        Control features are counted apart from the genes; without an exact
        read the table counts stay (with a note).
        """
        key = str(ds).upper()
        index = self._lazy_cell_transcript_index(key, cell_id, geometry)
        if index is None:
            payload = self._lazy_cell_table_display(
                key, cell_id, geometry, color, gene_visuals=gene_visuals, image_specs=image_specs)
            payload.update(self._cell_selection_common(key, cell_id, geometry, color, image_specs))
            payload.update(
                intensities_loading=False,
                transcripts_loading=False,
                transcript_note=self._lazy_cell_no_transcripts_note(key),
            )
            return payload
        coords_yx, genes = index.transcripts_for(cell_id)
        genes = np.asarray(genes, dtype=object)
        known = set(control_genes or ())
        is_control = np.fromiter(
            (str(g) in known or is_control_gene(g) for g in genes), dtype=bool, count=len(genes))
        ranked = ranked_gene_counts(genes[~is_control])
        controls = ranked_gene_counts(genes[is_control])
        if gene_visuals is None:
            gene_visuals = assign_gene_visuals(sorted(g for g, _c in ranked))
        control_total, control_features = int(np.count_nonzero(is_control)), len(controls)
        table_controls = self._lazy_cell_table_control_total(key, cell_id)
        if table_controls is not None:
            # ProSeg leaves control rows unassigned, so the read has none; the
            # count table's obs holds the per-cell totals (no feature split).
            control_total, control_features = table_controls, None
        payload = self._cell_selection_common(key, cell_id, geometry, color, image_specs)
        payload.update(
            gene_rows=[self._cell_gene_row(g, c, gene_visuals) for g, c in ranked],
            total=int(np.count_nonzero(~is_control)),
            total_label="Gene transcripts",
            control_total=control_total,
            control_features=control_features,
            control_rows=[{"gene": g, "count": int(c)} for g, c in controls],
            coords_yx=np.asarray(coords_yx, dtype=float),
            transcripts_loading=False,
            intensities_loading=False,
            transcript_source="indexed",
            transcript_note="",
            wta_caps=True,
        )
        return payload

    def _inspection_transcript_index(self, ds, cell_id, geometry, native_index):
        """Use source assignments when provided, otherwise the selected polygon.

        Cellpose/in-mask counts have no probabilistic assignment column. Their
        transcripts are the measured points inside that mask, including points
        assigned elsewhere by ProSeg.

        Lazy-transcript platforms (ATERA) never scan the store: the cell's
        assigned transcripts come from a two-phase read of only its tiles
        (:meth:`_lazy_cell_transcript_index`), empty when that is unavailable.
        """
        if self._uses_lazy_cell_queries(ds):
            index = self._lazy_cell_transcript_index(ds, cell_id, geometry)
            return index if index is not None else self._empty_cell_transcript_index()
        source, analysis = self._inspection_identity(ds)
        cache_key = (str(ds).upper(), source, analysis, normalize_cell_key(cell_id))
        if not hasattr(self, "_inspection_indexes"):
            self._inspection_indexes = {}
        if cache_key in self._inspection_indexes:
            return self._inspection_indexes[cache_key]
        if (native_index.slices and (source, analysis) == self._transcript_source_identity(ds)
                and source != "native"):
            return native_index
        sdata = self._inspection_sdata(ds)
        spec = cell_type_source(source)
        metadata = self._transcript_source_metadata(ds, source)
        if spec is not None and spec.method == "pciseq" and metadata is None:
            return self._empty_cell_transcript_index()
        shape = self._inspection_shape(ds)
        schema = getattr(sdata, "attrs", {}).get("merxen_schema", {})
        branch = next((entry for entry in schema.get("segmentations", {}).values()
                       if entry.get("shape") == shape), {})
        paired = self._paired_session is not None
        default_points = (self._paired_session.contract.profile(ds).points_key if paired
                          else "transcripts" if "transcripts" in sdata.points else
                          next((str(k) for k in sdata.points if not str(k).startswith("transcripts_pciseq_")), ""))
        points_key = str((metadata or branch).get("points") or default_points)
        if not points_key:
            # An image-only store has no transcript points: the cell has no
            # transcripts to list, which is not an inspection failure.
            return self._empty_cell_transcript_index()
        try:
            _, points, x, y, _ = self._resolve_points_columns_for(sdata, points_key)
            gene = resolve_gene_column(points)
            assignment = (metadata or branch).get("assignment_column")
            if source == "proseg_mask":
                assignment = None
            if not branch and not metadata and source == "proseg":
                if self._transcript_source_key(ds) == "native" and native_index.slices:
                    return native_index
                assignment = first_existing_col(points, ["assignment", "cell", "cell_id"])
            if gene is None:
                return self._empty_cell_transcript_index()
            if (source == "proseg" and assignment == "assignment"
                    and self._transcript_source_key(ds) == "native" and native_index.slices):
                return native_index
            if metadata and paired:
                display = self._paired_assignment_display_input(ds, metadata)
                if display is not None:
                    _, measured, dx, dy, dg = display
                    value = int(normalize_cell_key(cell_id)) if pd.api.types.is_numeric_dtype(points.dtypes[assignment]) else str(cell_id)
                    points = points[points[assignment] == value]
                    if hasattr(points, "compute"):
                        points = points.compute()
                    measured = measured[measured["transcript_id"].isin(points["transcript_id"].to_numpy())]
                    if hasattr(measured, "compute"):
                        measured = measured.compute()
                    points = assignment_points_in_display_frame(
                        points, measured, assignment_gene_col=gene,
                        display_gene_col=dg, assignment_col=assignment,
                        background_col=metadata["background_column"],
                        status_col=metadata.get("status_column"), coordinate_cols=(dx, dy))
                    x, y, gene = dx, dy, dg
            if assignment:
                # A cell click should not build a second whole-store index.
                # Lazy column filtering keeps I/O bounded and reduces encoding
                # and sorting to the few hundred transcripts for this cell.
                value = cell_id
                dtype = points.dtypes[assignment]
                if pd.api.types.is_numeric_dtype(dtype):
                    value = int(normalize_cell_key(cell_id))
                else:
                    value = str(cell_id)
                selected = points[points[assignment] == value][[x, y, gene, assignment]]
                index = build_cell_transcript_index(selected, x, y, gene, assignment)
                self._inspection_indexes[cache_key] = index
                return index
            xmin, ymin, xmax, ymax = geometry.bounds
            frame = points[(points[x] >= xmin) & (points[x] <= xmax)
                           & (points[y] >= ymin) & (points[y] <= ymax)][[x, y, gene]]
            if hasattr(frame, "compute"):
                frame = frame.compute()
            from shapely import intersects_xy
            inside = intersects_xy(geometry, frame[x].to_numpy(), frame[y].to_numpy())
            frame = frame.loc[inside].copy()
            frame["_inspection_cell"] = cell_id
            index = build_cell_transcript_index(frame, x, y, gene, "_inspection_cell")
            self._inspection_indexes[cache_key] = index
            return index
        except Exception as exc:
            raise RuntimeError(f"{ds} {source} transcript inspection failed: {exc}") from exc

    def _inspection_intensities(self, ds, cell_id, geometry, specs):
        sdata = self._inspection_sdata(ds)
        cellpose_shape = "MOSAIK_cellpose"
        if self._paired_session is not None:
            segmentation = self._paired_segmentation_for_cell_type(ds, "cellpose")
            cellpose_shape = segmentation.shape_key if segmentation else cellpose_shape
        else:
            quantification = self._dataset_quantification(ds)
            if quantification is not None and not quantification.is_cellpose:
                # e.g. Atera: statistics measured on the vendor cell boundaries.
                return self._stored_mask_intensities(ds, cell_id, geometry, quantification)
        shapes = getattr(sdata, "shapes", {})
        matched = None
        if cellpose_shape in shapes:
            if self._inspection_shape(ds) == cellpose_shape:
                matched = self._shape_for_cell_id(shapes[cellpose_shape], cell_id)
            else:
                matched = self._match_inspection_geometry(shapes[cellpose_shape], geometry)
        cfg = getattr(self, "datasets", {}).get(str(ds).upper())
        if self._paired_session is not None:
            cfg = self._paired_session.configs.get(str(ds).upper())
        path = getattr(cfg, "zarr_path", None)
        if path is not None and cellpose_quantification_table_available(path):
            if matched is None:
                return [(channel, None) for channel in cellpose_quantification_channel_labels(
                    [f for f in cellpose_quantification_features(path) if f.statistic == "mean"])], None
            label = normalize_cell_key(matched[0])
            if label.startswith("cellpose_"):
                label = label[len("cellpose_"):]
            return cellpose_cell_mean_intensities(path, label), matched[0]
        # Older stores can still calculate means, using the matched Cellpose
        # polygon whenever available rather than the clicked ProSeg boundary.
        return self._compute_cell_channel_intensities_from_specs(
            matched[1] if matched is not None else geometry, specs), matched[0] if matched else None

    def _stored_mask_intensities(self, ds, cell_id, geometry, quantification: MaskQuantification):
        """Stored per-cell means from a non-Cellpose quantification table.

        The clicked cell is matched to the quantified mask by id when it is that
        mask, otherwise by greatest overlap.
        """
        sdata = self._inspection_sdata(ds)
        shapes = getattr(sdata, "shapes", {})
        shape_key = quantification.shape_key
        matched = None
        if shape_key in shapes:
            if self._inspection_shape(ds) == shape_key:
                matched = self._shape_for_cell_id(shapes[shape_key], cell_id)
            elif geometry is not None:
                matched = self._match_inspection_geometry(shapes[shape_key], geometry)
        path = getattr((getattr(self, "datasets", {}) or {}).get(str(ds).upper()), "zarr_path", None)
        if matched is None:
            features = cellpose_quantification_features(path, quantification.table_key)
            return [
                (channel, None)
                for channel in cellpose_quantification_channel_labels(
                    [f for f in features if f.statistic == "mean"]
                )
            ], None
        label = normalize_cell_key(matched[0])
        return cellpose_cell_mean_intensities(path, label, quantification.table_key), matched[0]

    def _cell_selection_display(
        self,
        ds: str,
        cell_id,
        geometry,
        color: str,
        *,
        index: CellTranscriptIndex | None = None,
        gene_visuals: dict | None = None,
        image_specs=None,
    ) -> dict:
        """Compute panel data; intended to run in a worker thread."""
        key = str(ds).upper()
        if self._uses_lazy_cell_queries(key):
            return self._lazy_cell_selection_display(
                key, cell_id, geometry, color, gene_visuals=gene_visuals, image_specs=image_specs)
        if index is None:
            index = self._get_cell_transcript_index(ds)
        index = self._inspection_transcript_index(ds, cell_id, geometry, index)
        coords_yx, genes = index.transcripts_for(cell_id)

        if gene_visuals is None:
            gene_visuals = assign_gene_visuals(sorted({str(g) for g in genes.tolist()}))

        gene_rows = []
        for gene, count in ranked_gene_counts(genes):
            visual = gene_visuals.get(gene) if gene_visuals else None
            if visual is not None:
                rgba = tuple(visual.rgba)
                symbol = str(visual.symbol)
            else:
                rgba, symbol = (0.6, 0.6, 0.6, 1.0), "disc"
            gene_rows.append(
                {
                    "gene": gene,
                    "count": int(count),
                    "rgba": rgba,
                    "glyph": GENE_STATUS_SYMBOL_GLYPHS.get(symbol, "●"),
                }
            )

        try:
            centroid = geometry.centroid
            centroid_yx = (float(centroid.y), float(centroid.x))
        except Exception:
            centroid_yx = None
        try:
            area_um2 = float(geometry.area)
        except Exception:
            area_um2 = None

        specs = self._cell_image_specs() if image_specs is None else list(image_specs)
        cache_key = self._cell_intensity_cache_key(key, cell_id, specs)
        cache_key = (*cache_key, *self._inspection_identity(ds))
        intensity_result = self._cell_intensity_cache.get(cache_key)
        if intensity_result is None:
            intensity_result = self._inspection_intensities(ds, cell_id, geometry, specs)
            self._cell_intensity_cache[cache_key] = intensity_result
        intensities, cellpose_id = intensity_result

        annotation = self._cell_type_annotation_for_cell(key, cell_id, load=True)
        # Same source rule as the lazy path: a vendor-mask-only quantification
        # had its means read from that table, so the summary names that cell.
        source_label = self._intensity_cell_label(key) if cellpose_id is not None else None
        return {
            "cell_id": cell_id,
            "geometry": geometry,
            "color": str(color),
            "paths": self._polygon_to_napari_paths(geometry),
            "coords_yx": np.asarray(coords_yx, dtype=float),
            "centroid_yx": centroid_yx,
            "gene_rows": gene_rows,
            "total": int(len(genes)),
            "area": area_um2,
            "intensities": intensities,
            "cellpose_cell_id": cellpose_id,
            "intensity_cell_label": source_label,
            "loading": False,
            **annotation,
        }

    def _cell_selection_placeholder(
        self, dataset_name: str, cell_id, geometry, color: str
    ) -> dict:
        try:
            centroid = geometry.centroid
            centroid_yx = (float(centroid.y), float(centroid.x))
        except Exception:
            centroid_yx = None
        try:
            area_um2 = float(geometry.area)
        except Exception:
            area_um2 = None
        annotation = self._cell_type_annotation_for_cell(
            dataset_name, cell_id, load=False
        )
        return {
            "cell_id": cell_id,
            "geometry": geometry,
            "color": str(color),
            "paths": self._polygon_to_napari_paths(geometry),
            "coords_yx": np.empty((0, 2), dtype=float),
            "centroid_yx": centroid_yx,
            "gene_rows": [],
            "total": 0,
            "area": area_um2,
            "intensities": [],
            "loading": True,
            **annotation,
        }

    def _cell_index_build_inputs(self):
        try:
            _pk, points_obj, x_col, y_col, assignment_col, gene_col, _bg = self._resolve_gene_points_columns()
        except Exception:
            return None
        if gene_col is None or assignment_col is None:
            return None
        return points_obj, x_col, y_col, gene_col, assignment_col

    def _start_cell_selection_build(self, ds: str, cell_id, geometry, color: str):
        ds_key = str(ds).upper()
        norm = normalize_cell_key(cell_id)
        worker_key = (ds_key, norm, *self._transcript_source_identity(ds_key))
        if worker_key in self._cell_inspection_workers:
            return
        if self._uses_lazy_cell_queries(ds_key) and self._paired_session is None:
            self._start_lazy_cell_selection_build(ds_key, cell_id, geometry, color, worker_key)
            return
        generation = self._cell_inspection_generation
        index = self._cell_transcript_index.get(ds_key)
        if getattr(self, "_cell_transcript_index_sources", {}).get(ds_key, ("native", "")) != self._transcript_source_identity(ds_key):
            index = None
        state = self._gene_inspector_states.get(ds_key)
        visuals = dict(state.gene_visuals) if state is not None else None
        image_specs = self._cell_image_specs()

        def compute():
            # Intensity means can trigger dask/zarr reads. Share the bounded I/O
            # pool with startup jobs so several clicks cannot create a read storm.
            with self._store_io_slots:
                local_index = index
                if local_index is None:
                    local_index = self._empty_cell_transcript_index()
                payload = self._cell_selection_display(
                    ds_key,
                    cell_id,
                    geometry,
                    color,
                    index=local_index,
                    gene_visuals=visuals,
                    image_specs=image_specs,
                )
            return payload, local_index

        if thread_worker is None:
            try:
                payload, built_index = compute()
            except Exception as exc:
                self._handle_cell_selection_error(generation, worker_key, exc)
                return
            self._apply_cell_selection_payload(
                generation, worker_key, payload, built_index
            )
            return

        worker = thread_worker(compute)()
        worker.returned.connect(
            lambda result, gen=generation, wk=worker_key: self._apply_cell_selection_payload(
                gen, wk, result[0], result[1]
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, wk=worker_key: self._handle_cell_selection_error(
                gen, wk, exc
            )
        )
        self._cell_inspection_workers[worker_key] = worker
        worker.start()

    def _start_lazy_cell_selection_build(self, ds: str, cell_id, geometry, color: str, worker_key):
        """Two phases for a lazy platform: table counts first, then the exact read.

        Phase 1 (one count-table row, intensities, annotation) paints at once;
        phase 2 reads the cell's assigned transcripts from its tiles and
        replaces the rows, adding controls and links.  Neither builds an eager
        gene index nor scans the store.
        """
        generation = self._cell_inspection_generation
        state = self._gene_inspector_states.get(ds)
        visuals = dict(state.gene_visuals) if state is not None else None
        store = getattr(state, "store", None) if state is not None else None
        controls = set(getattr(store, "control_genes", ()) or ())
        image_specs = self._cell_image_specs()

        def table_phase():
            with self._store_io_slots:
                return self._lazy_cell_table_display(
                    ds, cell_id, geometry, color, gene_visuals=visuals, image_specs=image_specs)

        def indexed_phase():
            # The engine's own bounded reader pool does the I/O.
            return self._lazy_cell_selection_display(
                ds, cell_id, geometry, color, gene_visuals=visuals, image_specs=image_specs,
                control_genes=controls)

        def run(compute, on_done, on_error=None):
            on_error = on_error or self._handle_cell_selection_error
            if thread_worker is None:
                try:
                    result = compute()
                except Exception as exc:
                    on_error(generation, worker_key, exc)
                    return
                on_done(result)
                return
            worker = thread_worker(compute)()
            worker.returned.connect(on_done)
            worker.errored.connect(
                lambda exc, gen=generation, wk=worker_key: on_error(gen, wk, exc))
            self._cell_inspection_workers[worker_key] = worker
            worker.start()

        empty = self._empty_cell_transcript_index()

        def table_done(payload):
            if generation != self._cell_inspection_generation:
                return
            self._apply_cell_selection_payload(
                generation, worker_key, payload, empty,
                status=f"{ds}: cell {cell_id} table counts shown; reading its assigned transcripts…")
            if self._cell_selection_entry(ds, worker_key[1]) is None:
                return
            run(indexed_phase, lambda payload: self._apply_cell_selection_payload(
                generation, worker_key, payload, empty),
                self._handle_lazy_cell_exact_read_error)

        run(table_phase, table_done)

    def _cell_selection_entry(self, ds: str, norm: str) -> dict | None:
        for entry in self._selected_cells.get(str(ds).upper(), []):
            if normalize_cell_key(entry.get("cell_id")) == norm:
                return entry
        return None

    def _apply_cell_selection_payload(
        self,
        generation: int,
        worker_key: tuple[str, str],
        payload: dict,
        index: CellTranscriptIndex,
        status: str | None = None,
    ):
        if generation != self._cell_inspection_generation:
            return
        self._cell_inspection_workers.pop(worker_key, None)
        ds, norm = worker_key[:2]
        if self._paired_session is None and self.active_dataset != ds:
            return
        if len(worker_key) > 2 and tuple(worker_key[2:]) != self._transcript_source_identity(ds):
            return
        if self._paired_session is not None:
            if not hasattr(self, "_paired_cell_payloads"):
                self._paired_cell_payloads = {}
            self._paired_cell_payloads[(ds, norm, *self._inspection_identity(ds))] = payload
            self._update_paired_cell_info_overlay()
            return
        entries = self._selected_cells.get(ds, [])
        for entry in entries:
            if normalize_cell_key(entry.get("cell_id")) == norm:
                entry.update(payload)
                break
        self._rebuild_cell_highlights(ds)
        self._set_status(status or f"{ds}: cell {payload.get('cell_id')} statistics ready.")

    def _handle_lazy_cell_exact_read_error(
        self, generation: int, worker_key: tuple, exc
    ):
        """Phase 2 of a lazy-platform cell failed: keep the table counts.

        The phase-1 table counts are the first paint and also the fallback, so
        the entry keeps its gene rows; only the loading lines are cleared and a
        note says the exact read failed.
        """
        if generation != self._cell_inspection_generation:
            return
        self._cell_inspection_workers.pop(worker_key, None)
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        ds, norm = worker_key[:2]
        if len(worker_key) > 2 and tuple(worker_key[2:]) != self._transcript_source_identity(ds):
            return
        entry = self._cell_selection_entry(ds, norm)
        if entry is not None:
            entry.update(
                loading=False,
                transcripts_loading=False,
                intensities_loading=False,
                # Earlier means stay; without any, say they failed rather than
                # implying the dataset has no image channels.
                intensities_failed=not entry.get("intensities"),
                transcript_note="Assigned transcripts could not be read; showing the table counts.",
            )
            if self.active_dataset == ds:
                self._rebuild_cell_highlights(ds)
        self._set_status(f"{ds}: cell {worker_key[1]} assigned transcripts could not be read "
                         f"({message}); showing the table counts.")
        log.warning("[%s] Exact cell read failed; keeping table counts: %s", ds, message)

    def _handle_cell_selection_error(
        self, generation: int, worker_key: tuple[str, str], exc
    ):
        if generation != self._cell_inspection_generation:
            return
        self._cell_inspection_workers.pop(worker_key, None)
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        if self._paired_session is not None:
            ds, norm = worker_key[:2]
            if not hasattr(self, "_paired_cell_payloads"):
                self._paired_cell_payloads = {}
            self._paired_cell_payloads[(ds, norm, *self._inspection_identity(ds))] = {
                "loading": False, "inspection_error": str(message)}
            self._update_paired_cell_info_overlay()
            self._set_status(str(message))
            return
        for entry in self._selected_cells.get(worker_key[0], []):
            if normalize_cell_key(entry.get("cell_id")) == worker_key[1]:
                entry.update(loading=False, inspection_error=str(message))
        self._rebuild_cell_highlights(worker_key[0])
        self._set_status(f"{worker_key[0]} cell inspection failed: {message}")
        log.error("[%s] Cell inspection failed: %s", worker_key[0], message)

    def _add_cell_selection(self, ds: str, cell_id, geometry):
        """Add a cell to the highlighted set (existing highlights are kept)."""
        if geometry is None:
            return
        key = str(ds).upper()
        entries = self._selected_cells.setdefault(key, [])
        norm = normalize_cell_key(cell_id)
        if any(normalize_cell_key(entry["cell_id"]) == norm for entry in entries):
            return  # already highlighted; ignore repeat clicks on the same cell
        color = CELL_HIGHLIGHT_COLORS[len(entries) % len(CELL_HIGHLIGHT_COLORS)]
        entries.append(
            self._cell_selection_placeholder(key, cell_id, geometry, color)
        )
        self._rebuild_cell_highlights(ds)
        self._set_status(f"{ds}: loading statistics for cell {cell_id}…")
        self._start_cell_selection_build(ds, cell_id, geometry, color)

    def _rebuild_cell_highlights(self, ds: str):
        """Redraw boundary + link layers and the bottom bar for all highlights."""
        entries = self._selected_cells.get(str(ds).upper(), [])
        self._update_cell_boundary_layer(entries)
        self._update_cell_links_layer(entries)
        self._refresh_umap_highlights()
        if not entries:
            if self._cell_info_overlay is not None:
                self._cell_info_overlay.set_cells([])
            self._hide_cell_dock()
            return
        overlay = self._ensure_cell_info_overlay()
        if overlay is not None:
            overlay.set_cells(entries)
            self._show_cell_dock()

    def _clear_all_cell_selections(self):
        """Remove every highlight (boundary, links, panels) and hide the bar."""
        self._clear_paired_cell_selections()
        self._selected_cells.clear()
        self._remove_layer_by_name(CELL_INSPECTOR_BOUNDARY_LAYER)
        self._remove_layer_by_name(CELL_INSPECTOR_LINKS_LAYER)
        if self._cell_info_overlay is not None:
            self._cell_info_overlay.set_cells([])
        self._hide_cell_dock()
        self._refresh_umap_highlights()

    def _polygon_to_napari_paths(self, geometry) -> list[np.ndarray]:
        """Return ``(N, 2)`` napari ``(y, x)`` ring arrays for a (multi)polygon."""
        parts = geometry.geoms if getattr(geometry, "geom_type", "") == "MultiPolygon" else (geometry,)
        paths: list[np.ndarray] = []
        for part in parts:
            if part.is_empty:
                continue
            coords = np.asarray(part.exterior.coords, dtype=float)
            if coords.shape[0] < 3:
                continue
            paths.append(np.column_stack([coords[:, 1], coords[:, 0]]))  # (y, x)
        return paths

    def _mask_highlight_edge_width(self) -> float:
        """Outline width (in microns) marginally thicker than the loaded masks.

        The rasterised mask outlines are ``label_contour_width`` label-pixels
        wide, so their micron thickness is ``label_contour_width * um_per_pixel``.
        Drawing the highlight in micron (data) units at a small multiple of that
        makes it read as slightly thicker than neighbouring outlines at every
        zoom level without needing to track the camera.
        """
        prefix = "Segmentation | "
        outline_px = max(1, int(getattr(self.args, "label_contour_width", 1)))
        for layer in list(self.viewer.layers):
            if not str(getattr(layer, "name", "")).startswith(prefix):
                continue
            matrix = self._image_layer_affine_matrix(layer)
            if matrix is None:
                continue
            linear = matrix[:2, :2]
            sx = float(np.hypot(linear[0, 0], linear[1, 0]))
            sy = float(np.hypot(linear[0, 1], linear[1, 1]))
            um_per_px = (sx + sy) / 2.0
            if um_per_px > 0:
                return um_per_px * outline_px * CELL_BOUNDARY_WIDTH_FACTOR
        return CELL_BOUNDARY_FALLBACK_WIDTH_UM

    @contextmanager
    def _preserve_active_layer(self):
        """Inspection overlays must not activate new layer-control widgets."""
        selection = getattr(self.viewer.layers, "selection", None)
        events = getattr(selection, "events", None)
        if selection is None or events is None or not hasattr(events, "blocker_all"):
            yield
            return
        saved = list(selection)
        active = selection.active
        with events.blocker_all():
            try:
                yield
            finally:
                selection.clear()
                selection.update(layer for layer in saved if layer in self.viewer.layers)
                if active is None or active in self.viewer.layers:
                    selection.active = active

    def _add_inspection_shapes(self, *args, **kwargs):
        with self._preserve_active_layer():
            return self.viewer.add_shapes(*args, **kwargs)

    def _update_cell_boundary_layer(self, entries: list[dict]):
        all_paths: list[np.ndarray] = []
        edge_colors: list[np.ndarray] = []
        for entry in entries:
            rgba = rgba_array(entry.get("color", "#ffffff"), alpha=1.0)
            for path in entry.get("paths", []):
                all_paths.append(path)
                edge_colors.append(rgba)
        existing = self._get_layer_by_name(CELL_INSPECTOR_BOUNDARY_LAYER)
        if not all_paths:
            if existing is not None:
                existing.visible = False
            return
        if existing is not None:
            existing.data = all_paths
            existing.edge_color = np.asarray(edge_colors, dtype=float)
            existing.visible = True
            return
        try:
            self._add_inspection_shapes(
                all_paths,
                shape_type="polygon",
                name=CELL_INSPECTOR_BOUNDARY_LAYER,
                edge_color=np.asarray(edge_colors, dtype=float),
                face_color="transparent",
                edge_width=self._mask_highlight_edge_width(),
                opacity=1.0,
            )
        except Exception as exc:
            log.debug("Could not draw cell boundary highlight: %s", exc)

    @staticmethod
    def _cell_link_segments(entry: dict, cap: int | None = None) -> np.ndarray:
        """``(n, 2, 2)`` link segments of one cell: every transcript, or for a
        WTA-capped (lazy-platform) cell at most ``cap`` (evenly spaced, deterministic)."""
        if cap is None:
            cap = CELL_LINKS_MAX_PER_CELL if _cell_wta_capped(entry) else None
        centroid_yx = entry.get("centroid_yx")
        coords = entry.get("coords_yx")
        if centroid_yx is None or coords is None or len(coords) == 0:
            return np.empty((0, 2, 2), dtype=float)
        coords = np.asarray(coords, dtype=float).reshape(-1, 2)
        if cap is not None and len(coords) > cap:
            coords = coords[np.linspace(0, len(coords) - 1, cap).round().astype(np.int64)]
        segments = np.empty((len(coords), 2, 2), dtype=float)
        segments[:, 0, :] = coords
        segments[:, 1, 0] = float(centroid_yx[0])
        segments[:, 1, 1] = float(centroid_yx[1])
        return segments

    def _update_cell_links_layer(self, entries: list[dict]):
        lines: list[np.ndarray] = []
        for entry in entries:
            lines.extend(self._cell_link_segments(entry))
        existing = self._get_layer_by_name(CELL_INSPECTOR_LINKS_LAYER)
        if not lines:
            if existing is not None:
                existing.visible = False
            return
        if existing is not None:
            existing.data = lines
            # napari gives shapes added by a data swap width 1 and the current
            # colour, so restate the link style for every line.
            existing.edge_width = CELL_LINK_WIDTH
            existing.edge_color = "#ffffff"
            existing.visible = True
            return
        try:
            layer = self._add_inspection_shapes(
                lines,
                shape_type="line",
                name=CELL_INSPECTOR_LINKS_LAYER,
                edge_color="#ffffff",
                edge_width=CELL_LINK_WIDTH,
                opacity=float(CELL_LINK_COLOR[3]),
            )
        except Exception as exc:
            log.debug("Could not draw cell transcript links: %s", exc)
            return
        self._send_links_below_transcripts(layer)

    def _send_links_below_transcripts(self, links_layer):
        """Move the link layer beneath the transcript points so it never occludes them."""
        if self.active_dataset is None:
            return
        state = self._gene_inspector_states.get(str(self.active_dataset).upper())
        if state is None or not state.layer_names:
            return
        try:
            names = {str(n) for n in state.layer_names}
            layers = list(self.viewer.layers)
            gene_indices = [i for i, layer in enumerate(layers) if str(layer.name) in names]
            if not gene_indices:
                return
            target = min(gene_indices)
            src = self.viewer.layers.index(links_layer)
            if src > target:
                self.viewer.layers.move(src, target)
        except Exception as exc:
            log.debug("Could not reorder cell link layer: %s", exc)

    def _send_cell_types_below_transcripts(self, cell_type_layer):
        """Move the cell-type fill beneath the transcript points so they stay visible."""
        if self.active_dataset is None:
            return
        state = self._gene_inspector_states.get(str(self.active_dataset).upper())
        if state is None or not state.layer_names:
            return  # no transcripts loaded -> leave the fill where it is
        try:
            names = {str(n) for n in state.layer_names}
            layers = list(self.viewer.layers)
            gene_indices = [i for i, layer in enumerate(layers) if str(layer.name) in names]
            if not gene_indices:
                return
            target = min(gene_indices)
            src = self.viewer.layers.index(cell_type_layer)
            if src > target:
                self.viewer.layers.move(src, target)
        except Exception as exc:
            log.debug("Could not reorder cell-type overlay layer: %s", exc)

    def _image_layer_affine_matrix(self, layer) -> np.ndarray | None:
        """Return the 3x3 pixel->micron matrix for a 2D image layer."""
        affine = getattr(layer, "affine", None)
        if affine is None:
            return None
        matrix = getattr(affine, "affine_matrix", None)
        if matrix is None:
            try:
                matrix = np.asarray(affine, dtype=float)
            except Exception:
                return None
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 3:
            return None
        return matrix[-3:, -3:]

    def _compute_cell_channel_intensities(self, geometry) -> list[tuple[str, float | None]]:
        """Mean intensity of every loaded image channel within the cell polygon."""
        return self._compute_cell_channel_intensities_from_specs(
            geometry, self._cell_image_specs()
        )

    def _compute_cell_channel_intensities_from_specs(
        self, geometry, image_specs
    ) -> list[tuple[str, float | None]]:
        """Worker-safe intensity computation over captured image layer inputs."""
        rows: list[tuple[str, float | None]] = []
        for name, data, matrix in image_specs:
            try:
                value = mean_intensity_in_polygon(data, matrix, geometry)
            except Exception as exc:
                log.debug("Intensity computation failed for %s: %s", name, exc)
                value = None
            channel = name.split(" | ", 1)[1] if " | " in name else name
            rows.append((channel, value))
        return rows

    def _ensure_cell_info_overlay(self) -> CellInfoOverlay | None:
        if self._cell_info_overlay is not None:
            return self._cell_info_overlay
        try:
            parent = getattr(getattr(self.viewer, "window", None), "_qt_window", None)
            widget = CellInfoOverlay(parent if isinstance(parent, QWidget) else None)
        except Exception as exc:
            log.debug("Could not create cell info overlay: %s", exc)
            return None
        self._cell_info_overlay = widget
        # Dock as a wide bar along the bottom (best-effort: a fake viewer used in
        # tests has no docking API, in which case the bare widget still works).
        window = getattr(self.viewer, "window", None)
        if window is not None and hasattr(window, "add_dock_widget"):
            try:
                dock = window.add_dock_widget(widget, area="bottom", name="Cell inspector")
                if hasattr(dock, "setAttribute"):
                    dock.setAttribute(Qt.WA_ShowWithoutActivating, True)
                self._cell_info_dock = dock
                visibility_changed = getattr(dock, "visibilityChanged", None)
                if visibility_changed is not None:
                    # napari replaces the custom titlebar with a native one and
                    # back on every visibility change. On macOS that native
                    # window churn can leave the current full-screen Space.
                    # The inspector keeps its existing custom titlebar instead.
                    native_titlebar_reset = getattr(dock, "_on_visibility_changed", None)
                    if native_titlebar_reset is not None:
                        try:
                            visibility_changed.disconnect(native_titlebar_reset)
                        except (TypeError, RuntimeError):
                            pass
                    try:
                        visibility_changed.connect(self._on_cell_dock_visibility_changed)
                    except Exception:
                        pass
                self._hide_cell_dock()
            except Exception as exc:
                log.debug("Could not dock cell info overlay: %s", exc)
                self._cell_info_dock = None
        return self._cell_info_overlay

    def _show_cell_dock(self):
        dock = self._cell_info_dock
        if dock is not None:
            self._suppress_dock_visibility = True
            try:
                # Repeated show/raise requests can switch macOS Spaces when
                # the parent window is full screen. Updates need no activation.
                if getattr(dock, "isHidden", lambda: True)():
                    dock.show()
            except Exception:
                pass
            finally:
                self._suppress_dock_visibility = False
        elif self._cell_info_overlay is not None:
            self._cell_info_overlay.show()

    def _hide_cell_dock(self):
        dock = self._cell_info_dock
        if dock is not None:
            self._suppress_dock_visibility = True
            try:
                dock.hide()
            except Exception:
                pass
            finally:
                self._suppress_dock_visibility = False
        elif self._cell_info_overlay is not None:
            self._cell_info_overlay.hide()

    def _on_cell_dock_visibility_changed(self, visible: bool):
        """Closing the bottom window (its X) deselects every highlighted cell.

        napari's close button tears the dock down such that re-showing the same
        instance does not bring it back, so we also drop our references; the next
        cell selection then rebuilds a fresh dock (the window "comes back").
        """
        if visible or self._suppress_dock_visibility:
            return
        dock = self._cell_info_dock
        if dock is not None and hasattr(dock, "isHidden") and not dock.isHidden():
            return  # ancestor/Space visibility changed; the dock was not closed
        if (
            not self._selected_cells
            and not any(self._paired_selected_cells.values())
            and self._cell_info_dock is None
        ):
            return
        self._clear_all_cell_selections()
        self._teardown_cell_info_dock()

    def _teardown_cell_info_dock(self):
        """Drop the current dock/overlay so a later selection recreates them."""
        dock = self._cell_info_dock
        self._cell_info_dock = None
        self._cell_info_overlay = None
        if dock is None:
            return
        window = getattr(self.viewer, "window", None)
        remove = getattr(window, "remove_dock_widget", None) if window is not None else None
        if remove is None:
            return

        def _remove(target=dock, remover=remove):
            try:
                remover(target)
            except Exception:
                pass

        # Defer removal so we do not mutate the dock area from inside the dock's
        # own close/visibility event.
        try:
            QTimer.singleShot(0, _remove)
        except Exception:
            _remove()

    def _pick_gene_from_event(self, state: GeneInspectorState, event) -> str | None:
        if state.group_display_ranges is None:
            return None
        if getattr(state, "atera", None) is not None:
            # The viewport layer sits above the gene groups.
            gene = self._atera_pick_viewport_gene(state, event)
            if gene is not None:
                return gene
        # Later layers are visually on top, so query in reverse display order.
        for gi in reversed(range(len(state.layer_names))):
            layer = self._get_layer_by_name(state.layer_names[gi])
            if layer is None or not bool(getattr(layer, "visible", True)):
                continue
            idx = self._picked_point_index(layer, event)
            if idx is None:
                continue
            gene = self._gene_for_display_index(state, gi, idx)
            if gene is not None:
                return gene
        return None

    def _picked_point_index(self, layer, event) -> int | None:
        get_value = getattr(layer, "get_value", None)
        if get_value is None:
            return None
        position = getattr(event, "position", None)
        if position is None:
            return None
        kwargs = {
            "view_direction": getattr(event, "view_direction", None),
            "dims_displayed": getattr(event, "dims_displayed", None),
            "world": True,
        }
        for call_kwargs in (kwargs, {k: v for k, v in kwargs.items() if k != "world"}, {}):
            try:
                value = get_value(position, **call_kwargs)
                return self._coerce_picked_point_index(value)
            except TypeError:
                continue
            except Exception:
                return None
        return None

    def _coerce_picked_point_index(self, value) -> int | None:
        if value is None:
            return None
        if isinstance(value, (int, np.integer)):
            return int(value) if int(value) >= 0 else None
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return self._coerce_picked_point_index(value.item())
            values = value.tolist()
        elif isinstance(value, (tuple, list)):
            values = list(value)
        else:
            return None
        for item in values:
            idx = self._coerce_picked_point_index(item)
            if idx is not None:
                return idx
        return None

    def _gene_for_display_index(self, state: GeneInspectorState, group_index: int, point_index: int) -> str | None:
        if state.group_display_ranges is None:
            return None
        if group_index < 0 or group_index >= len(state.group_display_ranges):
            return None
        idx = int(point_index)
        for start, end, gene in state.group_display_ranges[group_index]:
            if int(start) <= idx < int(end):
                return str(gene)
        return None

    def _add_highlighted_gene(self, state: GeneInspectorState, gene: str):
        new_gene = str(gene)
        if state.highlighted_genes is None:
            state.highlighted_genes = []
        if new_gene in state.highlighted_genes:
            return
        state.highlighted_genes.append(new_gene)
        entry = state.store.gene_offsets.get(new_gene)
        if entry is not None:
            self._apply_gene_group_sizes(state, {int(entry[0])})
        self._set_gene_highlight_status(state)
        if getattr(state, "atera", None) is not None:
            self._atera_render_viewport(state)

    def _clear_highlighted_genes(self, state: GeneInspectorState):
        if not state.highlighted_genes:
            return
        groups: set[int] = set()
        for gene in state.highlighted_genes:
            entry = state.store.gene_offsets.get(str(gene))
            if entry is not None:
                groups.add(int(entry[0]))
        state.highlighted_genes = []
        self._apply_gene_group_sizes(state, groups)
        self._set_gene_highlight_status(state)
        if getattr(state, "atera", None) is not None:
            self._atera_render_viewport(state)

    def _discard_highlighted_genes(self, state: GeneInspectorState, genes: set[str]):
        if not state.highlighted_genes:
            return
        removed = set(state.highlighted_genes) & set(genes)
        if not removed:
            return
        groups: set[int] = set()
        for gene in removed:
            entry = state.store.gene_offsets.get(str(gene))
            if entry is not None:
                groups.add(int(entry[0]))
        state.highlighted_genes = [gene for gene in state.highlighted_genes if gene not in removed]
        self._apply_gene_group_sizes(state, groups)
        self._set_gene_highlight_status(state)
        if getattr(state, "atera", None) is not None:
            self._atera_render_viewport(state)

    def _apply_gene_group_sizes(self, state: GeneInspectorState, group_indices: set[int]):
        if state.group_display_ranges is None:
            return
        for gi in sorted(group_indices):
            if gi < 0 or gi >= len(state.layer_names):
                continue
            layer = self._get_layer_by_name(state.layer_names[gi])
            if layer is None:
                continue
            n_points = len(getattr(layer, "data", ()))
            ranges = state.group_display_ranges[gi] if gi < len(state.group_display_ranges) else []
            sizes = self._gene_group_size_array(state, n_points, ranges)
            try:
                layer.size = sizes if sizes is not None else float(state.spot_size)
            except Exception:
                pass

    def _set_gene_highlight_status(self, state: GeneInspectorState):
        highlighted_genes = list(state.highlighted_genes or [])
        if not highlighted_genes:
            self._set_status("Click on any transcript to highlight that gene")
            return
        lines = [self._gene_highlight_status_line(state, gene) for gene in highlighted_genes]
        lines.append("<br>Click in empty space to deselect all genes.")
        self._set_status("".join(lines))

    def _gene_highlight_status_line(self, state: GeneInspectorState, gene: str) -> str:
        visual = self._selection_slot_visual(state, gene) or state.gene_visuals.get(gene)
        symbol = getattr(visual, "symbol", state.store.gene_symbol(gene) or "disc")
        rgba = getattr(visual, "rgba", (1.0, 1.0, 1.0, 1.0))
        glyph = GENE_STATUS_SYMBOL_GLYPHS.get(str(symbol), "●")
        rgb = tuple(max(0, min(255, int(round(float(v) * 255)))) for v in rgba[:3])
        color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
        count = state.store.full_gene_count(gene)
        return (
            f"<span style='color:{color}; font-size:14pt'>{html.escape(glyph)}</span> "
            f"{html.escape(str(gene))}: {count:,} counts<br>"
        )

    def _gene_ordering_layout(self, state: GeneInspectorState):
        """Return ``(layout, labels)`` for the widget given the current ordering.

        ``layout`` is the ordered header/gene list; ``labels`` maps each gene to
        its "Broad / Fine" text (only used, and only populated, in A–Z mode).
        """
        store = state.store
        genes = (
            list(state.panel_genes)
            if state.panel_genes is not None
            else list(store.genes)
        )
        visuals = state.gene_visuals or {}
        layout: list[tuple] = []
        labels: dict[str, str] = {}

        if state.ordering == "alphabetical":
            layout = [("gene", gene) for gene in sorted(genes)]
            if state.reference:
                for gene in genes:
                    info = state.reference.get(gene)
                    if info:
                        fine = info.get("fine")
                        labels[gene] = f"{info['broad']} / {fine}" if fine else str(info["broad"])
            return layout, labels

        scheme = state.fine_scheme if state.ordering == "fine" else state.coarse_scheme
        for title, genes in getattr(scheme, "groups", []):
            rep = genes[len(genes) // 2] if genes else None
            rgba = getattr(visuals.get(rep), "rgba", (0.6, 0.6, 0.6, 1.0)) if rep else (0.6, 0.6, 0.6, 1.0)
            layout.append(("header", title, rgba))
            layout.extend(("gene", gene) for gene in genes)
        return layout, labels

    @staticmethod
    def _gene_control_set(state: GeneInspectorState) -> set:
        return set(
            state.panel_control_genes
            if state.panel_control_genes is not None
            else state.store.control_genes
        )

    def _selection_gene_layout(self, state: GeneInspectorState, layout: list[tuple]) -> list[tuple]:
        """Move every control feature under ONE trailing heading (selection mode).

        Control probes and codewords can outnumber the genes several times over
        on Atera (6.6k controls next to 18k genes), so they fold away under a
        single "Control / blank probes" heading with their count instead of
        being scattered through the list or the cell-type groups.
        """
        controls = self._gene_control_set(state)
        if not controls:
            return layout
        out: list[tuple] = []
        pending_header: tuple | None = None
        control_rows: list[str] = []
        for entry in layout:
            if entry[0] == "header":
                if entry[1] == CONTROL_GROUP_TITLE:
                    pending_header = None
                    continue
                pending_header = entry
                continue
            gene = str(entry[1])
            if gene in controls:
                control_rows.append(gene)
                continue
            if pending_header is not None:
                out.append(pending_header)
                pending_header = None
            out.append(entry)
        if control_rows:
            out.append(("header", CONTROL_GROUP_TITLE, (0.6, 0.6, 0.6, 1.0)))
            out.extend(("gene", gene) for gene in sorted(control_rows))
        return out

    def _selection_slot_visual(self, state: GeneInspectorState, gene: str):
        """The slot colour of a selected gene (selection mode), else ``None``.

        The eager point store groups points by their build-time symbol, so the
        slot recolours a gene but keeps the symbol its layer draws.
        """
        allocator = getattr(state, "slot_allocator", None)
        if allocator is None:
            return None
        visual = allocator.visual(gene)
        if visual is None:
            return None
        symbol = state.store.gene_symbol(gene) or visual.symbol
        return GeneVisual(rgba=visual.rgba, symbol=symbol)

    def _paint_gene_points(self, state: GeneInspectorState, gene: str, rgba) -> int | None:
        """Fill one gene's contiguous run in its store group with ``rgba``."""
        entry = state.store.gene_offsets.get(str(gene))
        if entry is None:
            return None
        gi, fg_start, _fg_end, bg_end = entry
        if gi >= len(state.store.group_colors):
            return None
        state.store.group_colors[gi][int(fg_start):int(bg_end)] = np.asarray(rgba, dtype=np.float32)
        return int(gi)

    def _apply_selection_slots(
        self, state: GeneInspectorState, genes, on: bool
    ) -> tuple[list[str], set[int]]:
        """Allocate (or free) colour slots for ``genes``; returns (accepted, groups).

        Genes past the slot cap are refused; freed genes get their scheme colour
        back. Only touched groups are returned for a recolour.
        """
        allocator = getattr(state, "slot_allocator", None)
        accepted: list[str] = []
        groups: set[int] = set()
        widget_visuals: dict = {}
        for gene in genes:
            gene = str(gene)
            if on:
                if allocator.allocate(gene) is None:
                    continue
                visual = self._selection_slot_visual(state, gene)
            else:
                allocator.release(gene)
                visual = state.gene_visuals.get(gene)
            accepted.append(gene)
            if visual is not None:
                widget_visuals[gene] = visual
                gi = self._paint_gene_points(state, gene, visual.rgba)
                if gi is not None:
                    groups.add(gi)
        widget = self._gene_inspector_widget
        if widget_visuals and widget is not None and hasattr(widget, "set_gene_visuals"):
            widget.set_gene_visuals(widget_visuals)
        return accepted, groups

    def _reapply_selection_slot_colours(self, state: GeneInspectorState) -> None:
        """Re-paint the slot colours after a scheme recolour overwrote them."""
        if getattr(state, "slot_allocator", None) is None:
            return
        for gene in state.slot_allocator.genes:
            visual = self._selection_slot_visual(state, gene)
            if visual is not None:
                self._paint_gene_points(state, gene, visual.rgba)

    def _refuse_selection_overflow(self, state: GeneInspectorState, refused: list[str]) -> None:
        cap = getattr(state.slot_allocator, "cap", GENE_SELECTION_SLOT_CAP)
        self._set_status(
            f"Selection is full ({cap}/{cap} genes); not shown: "
            + ", ".join(refused[:5])
            + (" …" if len(refused) > 5 else "")
            + ". Untick a gene before adding another."
        )
        widget = self._gene_inspector_widget
        if widget is not None and hasattr(widget, "sync_checked_genes"):
            widget.sync_checked_genes(state.enabled_genes)

    def _populate_gene_inspector(self, state: GeneInspectorState):
        """(Re)build the gene inspector list widget for ``state``'s ordering."""
        widget = self._gene_inspector_widget
        if widget is None:
            return
        store = state.store
        self._publish_transcript_sources(state)
        layout, labels = self._gene_ordering_layout(state)
        widget.set_ordering_available(
            state.broad_ordering_available,
            state.ordering,
            fine_available=state.fine_ordering_available,
            reference_summary=state.reference_summary,
        )
        selection = getattr(state, "panel_mode", GENE_PANEL_MODE_FULL) == GENE_PANEL_MODE_SELECTION
        gene_visuals = state.gene_visuals or {}
        extra: dict = {}
        if selection:
            layout = self._selection_gene_layout(state, layout)
            slot_visuals = {
                gene: visual
                for gene in getattr(state.slot_allocator, "genes", [])
                for visual in [self._selection_slot_visual(state, gene)]
                if visual is not None
            }
            if slot_visuals:
                gene_visuals = {**gene_visuals, **slot_visuals}
            extra = {
                "mode": GENE_PANEL_MODE_SELECTION,
                "selection_cap": getattr(state.slot_allocator, "cap", GENE_SELECTION_SLOT_CAP),
                "overview": bool(state.overview_visible),
            }
        widget.populate(
            "PAIRED" if self._paired_session is not None else state.dataset,
            layout,
            gene_visuals,
            (
                dict(state.panel_gene_counts)
                if state.panel_gene_counts is not None
                else dict(store.source_gene_counts or store.gene_counts)
            ),
            (
                set(state.panel_control_genes)
                if state.panel_control_genes is not None
                else set(store.control_genes)
            ),
            set(state.enabled_genes),
            labels,
            state.ordering,
            state.hide_assigned,
            state.hide_background,
            state.show_controls,
            state.spot_size,
            state.colour_by_assignment,
            **extra,
        )

    def _gene_states_for_control(self, dataset_name: str) -> tuple[GeneInspectorState, ...]:
        if self._paired_session is not None:
            return tuple(
                state
                for platform in ("MERSCOPE", "XENIUM")
                for state in [self._gene_inspector_states.get(platform)]
                if state is not None
            )
        state = self._gene_inspector_states.get(str(dataset_name).upper())
        return () if state is None else (state,)

    def set_gene_ordering(self, dataset_name: str, kind: str):
        """Switch the gene list ordering (broad / fine / A–Z).

        Broad and fine each recolour the transcript points (symbols are shared, so
        only colours and the list grouping change); A–Z keeps the current colours
        and just relists the genes flat with their cell-type labels.
        """
        states = self._gene_states_for_control(dataset_name)
        if not states:
            return
        kind = str(kind)
        for state in states:
            if kind in ("coarse", "fine"):
                if kind == "coarse" and not state.broad_ordering_available:
                    continue
                if kind == "fine" and not state.fine_ordering_available:
                    continue
                scheme = state.coarse_scheme if kind == "coarse" else state.fine_scheme
                if scheme is None:
                    continue
                if state.color_kind != kind:
                    state.store.recolor(scheme.visuals)
                    state.gene_visuals = scheme.visuals
                    state.color_kind = kind
                    self._reapply_selection_slot_colours(state)
                    self._recolor_gene_group_layers(state, group_indices=None)
                    if state.highlighted_genes:
                        self._set_gene_highlight_status(state)
                state.ordering = kind
            else:
                state.ordering = "alphabetical"
        self._populate_gene_inspector(states[0])
        self._atera_display_changed(dataset_name)

    def _selection_overflow_refused(self, states, genes) -> bool:
        """Refuse (once, for every state) a tick that would exceed a slot cap.

        Paired states keep lock-stepped allocators, so the check runs before
        either state changes: the pair is refused together with one status
        rather than one platform accepting what the other refuses.
        """
        wanted = [str(g) for g in genes]
        for state in states:
            allocator = getattr(state, "slot_allocator", None)
            if allocator is None:
                continue
            fresh = [g for g in dict.fromkeys(wanted) if g not in allocator]
            if fresh and len(allocator) + len(fresh) > allocator.cap:
                self._refuse_selection_overflow(state, fresh)
                return True
        return False

    def set_gene_visible(self, dataset_name: str, gene: str, on: bool):
        gene = str(gene)
        states = self._gene_states_for_control(dataset_name)
        if on and self._selection_overflow_refused(states, [gene]):
            return
        for state in states:
            if getattr(state, "slot_allocator", None) is not None:
                accepted, groups = self._apply_selection_slots(state, [gene], bool(on))
                if not accepted:
                    self._refuse_selection_overflow(state, [gene])
                    continue
                self._recolor_gene_group_layers(state, group_indices=groups)
            if on:
                state.enabled_genes.add(gene)
            else:
                state.enabled_genes.discard(gene)
                self._discard_highlighted_genes(state, {gene})
            entry = state.store.gene_offsets.get(gene)
            if entry is None:
                continue
            self._schedule_gene_group_rebuild(state, entry[0])
        self._atera_selection_changed(dataset_name)

    def set_genes_visible(self, dataset_name: str, genes: list[str], on: bool):
        """Show/hide a batch of genes at once (used by group-heading clicks)."""
        on = bool(on)
        states = self._gene_states_for_control(dataset_name)
        if on and self._selection_overflow_refused(states, genes):
            # All or nothing: a heading never half-enables past the cap.
            return
        for state in states:
            groups: set[int] = set()
            if getattr(state, "slot_allocator", None) is not None:
                wanted = [str(g) for g in genes]
                fresh = [g for g in wanted if g not in state.slot_allocator]
                if on and len(state.slot_allocator) + len(fresh) > state.slot_allocator.cap:
                    # All or nothing: a heading never half-enables past the cap.
                    self._refuse_selection_overflow(state, fresh)
                    continue
                accepted, slot_groups = self._apply_selection_slots(state, wanted, on)
                genes = accepted
                self._recolor_gene_group_layers(state, group_indices=slot_groups)
            for gene in genes:
                if on:
                    state.enabled_genes.add(str(gene))
                else:
                    state.enabled_genes.discard(str(gene))
                entry = state.store.gene_offsets.get(str(gene))
                if entry is None:
                    continue
                groups.add(int(entry[0]))
            if not groups:
                continue
            if not on:
                self._discard_highlighted_genes(state, {str(g) for g in genes})
            self._rebuild_gene_group_layers(state, group_indices=groups)
        self._atera_selection_changed(dataset_name)

    def set_all_genes_visible(self, dataset_name: str, on: bool):
        for state in self._gene_states_for_control(dataset_name):
            store = state.store
            genes = (
                state.panel_genes
                if state.panel_genes is not None
                else store.genes
            )
            control_genes = (
                state.panel_control_genes
                if state.panel_control_genes is not None
                else store.control_genes
            )
            if getattr(state, "slot_allocator", None) is not None:
                if on:
                    # Selection mode never ticks every gene; the overview shows them.
                    self.set_gene_overview(dataset_name, True)
                    continue
                released = list(state.slot_allocator.genes)
                _accepted, groups = self._apply_selection_slots(state, released, False)
                self._recolor_gene_group_layers(state, group_indices=groups)
                widget = self._gene_inspector_widget
                if widget is not None and hasattr(widget, "sync_checked_genes"):
                    widget.sync_checked_genes(())
            if on:
                state.enabled_genes = {
                    gene
                    for gene in genes
                    if state.show_controls or gene not in control_genes
                }
            else:
                state.enabled_genes = set()
                self._clear_highlighted_genes(state)
            self._rebuild_gene_group_layers(state, group_indices=None)
        self._atera_selection_changed(dataset_name)

    def set_gene_overview(self, dataset_name: str, on: bool):
        """Selection mode's "All-transcript overview" switch.

        For an in-memory point store this draws every real gene (controls stay
        hidden) in its scheme colour on top of the selected genes; turning it
        off leaves only the selection.
        """
        states = self._gene_states_for_control(dataset_name)
        for state in states:
            if getattr(state, "panel_mode", GENE_PANEL_MODE_FULL) != GENE_PANEL_MODE_SELECTION:
                continue
            state.overview_visible = bool(on)
            self._rebuild_gene_group_layers(state, group_indices=None)
        widget = self._gene_inspector_widget
        if widget is not None and hasattr(widget, "set_overview_checked"):
            widget.set_overview_checked(any(getattr(state, "overview_visible", False) for state in states))
        self._atera_overview_changed(dataset_name)
        self._atera_selection_changed(dataset_name)

    def set_gene_spot_size(self, dataset_name: str, size: float):
        for state in self._gene_states_for_control(dataset_name):
            state.spot_size = float(size)
            if state.highlighted_genes:
                self._apply_gene_group_sizes(state, set(range(len(state.layer_names))))
                continue
            for name in state.layer_names:
                layer = self._get_layer_by_name(name)
                if layer is not None:
                    try:
                        layer.size = float(size)
                    except Exception:
                        pass
        self._atera_display_changed(dataset_name)

    def set_gene_hide_background(self, dataset_name: str, on: bool):
        for state in self._gene_states_for_control(dataset_name):
            state.hide_background = bool(on)
            self._rebuild_gene_group_layers(state, group_indices=None)
        self._atera_display_changed(dataset_name)

    def set_gene_hide_assigned(self, dataset_name: str, on: bool):
        for state in self._gene_states_for_control(dataset_name):
            state.hide_assigned = bool(on)
            self._rebuild_gene_group_layers(state, group_indices=None)
        self._atera_display_changed(dataset_name)

    def set_gene_colour_by_assignment(self, dataset_name: str, on: bool):
        states = self._gene_states_for_control(dataset_name)
        for state in states:
            state.colour_by_assignment = bool(on)
            self._recolor_gene_group_layers(state, group_indices=None)
        if not states:
            return
        widget = self._gene_inspector_widget
        if widget is not None and hasattr(widget, "refresh_decorations"):
            # Only the icons can change: one DecorationRole update, no model reset.
            widget.refresh_decorations()
        else:
            self._populate_gene_inspector(states[0])
        self._atera_display_changed(dataset_name)

    def set_gene_show_controls(self, dataset_name: str, on: bool):
        for state in self._gene_states_for_control(dataset_name):
            state.show_controls = bool(on)
            if not on:
                # Turning controls off hides any control genes that were enabled.
                control_genes = (
                    state.panel_control_genes
                    if state.panel_control_genes is not None
                    else state.store.control_genes
                )
                self._discard_highlighted_genes(state, set(control_genes))
                if getattr(state, "slot_allocator", None) is not None:
                    selected_controls = [
                        g for g in state.slot_allocator.genes if g in set(control_genes)
                    ]
                    if selected_controls:
                        _accepted, groups = self._apply_selection_slots(
                            state, selected_controls, False
                        )
                        self._recolor_gene_group_layers(state, group_indices=groups)
                state.enabled_genes -= set(control_genes)
                self._rebuild_gene_group_layers(state, group_indices=None)
                widget = self._gene_inspector_widget
                if (
                    getattr(state, "slot_allocator", None) is not None
                    and widget is not None
                    and hasattr(widget, "sync_checked_genes")
                ):
                    widget.sync_checked_genes(state.enabled_genes)
        self._atera_selection_changed(dataset_name)

    # -- Cell-type mask colouring ------------------------------------------

    def _cell_type_state(self, dataset_name: str) -> CellTypeOverlayState:
        ds = str(dataset_name).upper()
        cfg = self.datasets.get(ds)
        zarr_path = getattr(cfg, "zarr_path", None)
        store_path = (
            str(Path(zarr_path).expanduser().absolute())
            if zarr_path is not None
            else None
        )
        state = self._cell_type_states.get(ds)
        if state is None or state.store_path != store_path:
            state = CellTypeOverlayState(
                dataset=ds,
                store_path=store_path,
                opacity=float(getattr(self.args, "shape_opacity", 0.95)),
            )
            default = self._default_cell_type_source(zarr_path)
            if default is not None:
                state.segmentation = default
            self._cell_type_states[ds] = state
        return state

    @staticmethod
    def _default_cell_type_source(zarr_path) -> str | None:
        """Store-aware default cell-type source, or ``None`` to keep ``"proseg"``.

        When the store has no ProSeg mask, the first clustering source whose
        mask is present (``"original"`` on an Atera store). Metadata only.
        """
        if zarr_path is None or not Path(zarr_path).exists():
            return None
        if cell_type_shape_key_for_source(zarr_path, "proseg") is not None:
            return None
        for source in CELL_TYPE_SOURCES:
            if source.method != "clustering":
                continue
            if cell_type_shape_key_for_source(zarr_path, source.key) is not None:
                return source.key
        return None

    def _cell_type_layer_name(self, dataset: str, segmentation: str) -> str:
        return make_layer_name(dataset, "cell_types", str(segmentation))

    def _mask_shape_key_for_source(self, source_key: str) -> str | None:
        """Resolve the segmentation mask shape key a cell-type source colours.

        A source (e.g. ``"proseg"``/``"proseg_mask"``) names candidate mask shape
        keys; the first present in the store wins (then the store's
        ``merxen_schema`` registration). Unknown sources try the historical
        ``MOSAIK_<source>`` name. ``None`` when no candidate mask is present.
        """
        cfg = getattr(self, "datasets", {}).get(getattr(self, "active_dataset", None))
        exact = cell_type_shape_key_for_source(getattr(cfg, "zarr_path", None), source_key)
        if exact:
            return exact
        source = cell_type_source(source_key)
        candidates = source.mask_shape_keys if source is not None else (f"MOSAIK_{source_key}",)
        shapes = self._active_sdata.shapes if self._active_sdata is not None else {}
        for candidate in candidates:
            if candidate in shapes:
                return candidate
        return None

    def _load_cell_type_data(self, state: CellTypeOverlayState, segmentation: str) -> bool:
        """Cache assignments + colour schemes for ``segmentation``; True if present.

        Results are memoised per segmentation (``None`` recorded when a store has
        no clustering table), so switching level or toggling a type never re-reads
        the store.
        """
        seg = str(segmentation)
        if seg in state.assignments:
            source = cell_type_source(seg)
            if getattr(source, "method", "") != "pciseq":
                return state.assignments[seg] is not None
            metadata = self._transcript_source_metadata(state.dataset, seg)
            cached = state.assignments[seg]
            if metadata is not None and cached is not None and getattr(cached, "analysis_id", "") == metadata["analysis_id"]:
                return True
            state.assignments.pop(seg, None)
        cfg = self.datasets.get(state.dataset)
        zarr_path = getattr(cfg, "zarr_path", None)
        assignments = load_cell_type_assignments(zarr_path, seg) if zarr_path is not None else None
        return self._cache_cell_type_data(state, seg, assignments)

    @staticmethod
    def _cache_cell_type_data(
        state: CellTypeOverlayState, segmentation: str, assignments
    ) -> bool:
        """Install assignments, palette schemes and the normalized-id lookup."""
        seg = str(segmentation)
        state.assignments[seg] = assignments
        if assignments is None:
            state.schemes.pop(seg, None)
            state.enabled.pop(seg, None)
            state.annotation_lookup.pop(seg, None)
            return False
        schemes = build_assignment_color_schemes([assignments])
        state.schemes[seg] = schemes
        # Default: every type shown, tracked independently for each level.
        state.enabled[seg] = {
            kind: set(scheme.order) for kind, scheme in schemes.items()
        }
        state.annotation_lookup[seg] = {
            normalize_cell_key(cid): (str(broad), str(fine), row)
            for row, (cid, broad, fine) in enumerate(zip(
                np.asarray(assignments.cell_ids).tolist(),
                np.asarray(assignments.broad).tolist(),
                np.asarray(assignments.fine).tolist(),
            ))
        }
        return True

    def _start_cell_annotation_prefetch(
        self, state: CellTypeOverlayState, available: dict[str, bool]
    ) -> None:
        """Load hover/inspector annotations without blocking cursor movement."""
        segmentation = self._cell_inspector_annotation_source(state)
        if segmentation is None or available.get(segmentation) is False:
            return
        if segmentation in state.assignments:
            return
        cfg = self.datasets.get(state.dataset)
        zarr_path = getattr(cfg, "zarr_path", None)
        if zarr_path is None:
            return
        source = cell_type_source(segmentation)
        metadata = self._transcript_source_metadata(state.dataset, segmentation) if getattr(source, "method", "") == "pciseq" else None
        analysis_id = (metadata or {}).get("analysis_id", "")
        key = (state.dataset, state.store_path, str(segmentation), analysis_id)
        if key in self._cell_annotation_workers:
            return

        def compute():
            with self._store_io_slots:
                return load_cell_type_assignments(zarr_path, segmentation)

        def apply(assignments):
            self._cell_annotation_workers.pop(key, None)
            current = self._cell_type_states.get(state.dataset)
            if current is not state:
                return
            latest = self._transcript_source_metadata(state.dataset, segmentation) if getattr(source, "method", "") == "pciseq" else None
            if analysis_id != (latest or {}).get("analysis_id", ""):
                return
            self._cache_cell_type_data(current, segmentation, assignments)
            self._refresh_cell_selection_annotations(state.dataset)

        def handle_error(exc):
            self._cell_annotation_workers.pop(key, None)
            log.debug("Cell annotation prefetch failed: %s", exc)

        if thread_worker is None:
            apply(compute())
            return
        worker = thread_worker(compute)()
        worker.returned.connect(apply)
        worker.errored.connect(handle_error)
        self._cell_annotation_workers[key] = worker
        worker.start()

    @staticmethod
    def _cell_type_counts(assignments, kind: str, min_bootstrap: float = 0.0) -> dict[str, int]:
        labels = np.asarray(assignments.labels_for(kind, min_bootstrap))
        values, counts = np.unique(labels[pd.notna(labels)], return_counts=True)
        return {str(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}

    def _populate_cell_type_panel(self, state: CellTypeOverlayState):
        """(Re)build the cell-type tick list for the active segmentation + level."""
        widget = self._cell_type_widget
        if widget is None:
            return
        seg = state.segmentation
        kind = state.kind or "broad"
        schemes = state.schemes.get(seg)
        assignments = state.assignments.get(seg)
        if schemes is None or assignments is None:
            widget.set_dataset(state.dataset)
            widget.set_status(f"No cell-type annotations stored for {seg} segmentation.")
            return
        scheme = schemes[kind]
        enabled = state.enabled[seg][kind]
        counts = self._cell_type_counts(assignments, kind, state.min_bootstrap)
        self._update_bootstrap_control(widget, state, seg, kind)
        broad_colors = schemes["broad"].colors if "broad" in schemes else {}
        layout: list[tuple] = []
        for title, members in scheme.groups:
            # Fine headers take their broad class's hue; the single broad header
            # is a neutral grey (its rows already carry the distinct hues).
            header_rgba = broad_colors.get(title, (0.6, 0.6, 0.6, 1.0)) if kind == "fine" else (0.6, 0.6, 0.6, 1.0)
            layout.append(("header", title, header_rgba))
            layout.extend(("type", member) for member in members)
        widget.populate(
            state.dataset,
            layout,
            scheme.colors,
            counts,
            set(enabled),
            seg,
            kind,
            state.opacity,
        )

    def _paired_segmentation_for_cell_type(
        self,
        platform: str,
        source_key: str,
    ) -> SegmentationProfile | None:
        """Resolve a cell-type source to its exact contract label branch."""
        session = self._paired_session
        source = cell_type_source(source_key)
        if session is None or source is None:
            return None
        platform = str(platform).upper()
        profile = session.contract.profile(platform)
        metadata = self._transcript_source_metadata(platform, source_key) if getattr(source, "method", "") == "pciseq" else None
        if getattr(source, "method", "") == "pciseq" and metadata is None:
            return None
        native_shapes = (str(metadata["shape"]),) if metadata is not None else source.mask_shape_keys
        candidate_shapes = set(native_shapes)
        if platform == "MERSCOPE":
            shape_mapping = session.contract.mappings.get("shapes", {})
            candidate_shapes = {
                str(shape_mapping[shape_key])
                for shape_key in native_shapes
                if shape_key in shape_mapping
            }
        for segmentation in profile.segmentations:
            if (
                segmentation.label_key is not None
                and segmentation.shape_key in candidate_shapes
            ):
                return segmentation

        if metadata is not None:
            return None

        # Schema branch names are stable in most stores, so retain a precise
        # logical-key fallback for sources whose historical mask name differs.
        logical_candidates = {str(metadata["segmentation"]) if metadata is not None else str(source.key)}
        if source.key == "proseg_mask":
            logical_candidates.add("proseg")
        return next(
            (
                segmentation
                for segmentation in profile.segmentations
                if (
                    segmentation.label_key is not None
                    and segmentation.logical_key in logical_candidates
                )
            ),
            None,
        )

    def _paired_cell_type_states(self) -> tuple[CellTypeOverlayState, ...]:
        if self._paired_session is None:
            return ()
        return tuple(
            self._cell_type_state(platform)
            for platform in ("MERSCOPE", "XENIUM")
        )

    def _synchronize_paired_cell_type_schemes(
        self,
        states: tuple[CellTypeOverlayState, ...],
    ) -> bool:
        """Install one union-derived label palette in every paired state."""
        if not states:
            return False
        segmentation = states[0].segmentation
        if any(state.segmentation != segmentation for state in states):
            return False
        assignments = [state.assignments.get(segmentation) for state in states]
        if any(item is None for item in assignments):
            return False

        disabled_by_kind: dict[str, set[str]] = {key: set() for key in CELL_TYPE_LEVEL_LABELS}
        for state in states:
            old_schemes = state.schemes.get(segmentation, {})
            old_enabled = state.enabled.get(segmentation, {})
            for kind in CELL_TYPE_LEVEL_LABELS:
                old_scheme = old_schemes.get(kind)
                if old_scheme is None:
                    continue
                enabled = old_enabled.get(kind, set(old_scheme.order))
                disabled_by_kind[kind].update(set(old_scheme.order) - set(enabled))

        shared_schemes = build_assignment_color_schemes(assignments)
        shared_enabled = {
            kind: set(scheme.order) - disabled_by_kind[kind]
            for kind, scheme in shared_schemes.items()
        }
        for state in states:
            state.schemes[segmentation] = shared_schemes
            state.enabled[segmentation] = {
                kind: set(labels) for kind, labels in shared_enabled.items()
            }
        return True

    def _populate_paired_cell_type_panel(
        self,
        states: tuple[CellTypeOverlayState, ...],
    ) -> None:
        """Populate the shared cell-type controls from both datasets' labels."""
        widget = self._cell_type_widget
        if widget is None or not states:
            return
        state = states[0]
        segmentation = state.segmentation
        kind = state.kind or "broad"
        self._update_bootstrap_control(widget, state, segmentation, kind)
        schemes = state.schemes.get(segmentation)
        if schemes is None:
            widget.set_dataset("PAIRED")
            widget.set_status(
                f"No shared cell-type annotations stored for {segmentation} segmentation."
            )
            return
        scheme = schemes[kind]
        counts: dict[str, int] = {}
        for paired_state in states:
            assignments = paired_state.assignments.get(segmentation)
            if assignments is None:
                continue
            for label, count in self._cell_type_counts(assignments, kind, paired_state.min_bootstrap).items():
                counts[label] = counts.get(label, 0) + int(count)
        broad_colors = schemes["broad"].colors if "broad" in schemes else {}
        layout: list[tuple] = []
        for title, members in scheme.groups:
            header_rgba = (
                broad_colors.get(title, (0.6, 0.6, 0.6, 1.0))
                if kind == "fine"
                else (0.6, 0.6, 0.6, 1.0)
            )
            layout.append(("header", title, header_rgba))
            layout.extend(("type", member) for member in members)
        widget.populate(
            "PAIRED",
            layout,
            scheme.colors,
            counts,
            set(state.enabled[segmentation][kind]),
            segmentation,
            kind,
            state.opacity,
        )

    def _clear_paired_cell_type_layers(self) -> None:
        registry = self._paired_registry
        if registry is not None:
            for key in list(registry.slot_keys):
                if key.role == "cell_types":
                    self._remove_paired_slot(key)
        for state in self._paired_cell_type_states():
            state.layer_name = None

    def _apply_paired_cell_type_layers(
        self, states: tuple[CellTypeOverlayState, ...]
    ) -> int:
        session = self._paired_session
        registry = self._paired_registry
        if session is None or registry is None:
            return 0
        self._clear_paired_cell_type_layers()
        affine = self._paired_napari_affine(session.contract)
        added = 0
        for state in states:
            segmentation = self._paired_segmentation_for_cell_type(
                state.dataset,
                state.segmentation,
            )
            if segmentation is None:
                state.layer_name = None
                continue
            levels, label_key = self._paired_label_levels(
                state.dataset, segmentation, outline=False
            )
            color_dict = self._cell_type_color_dict(state)
            if not levels or color_dict is None:
                state.layer_name = None
                continue
            identity = LayerIdentity(
                state.dataset, "cell_types", state.segmentation
            )
            layer = napari.layers.Labels(
                levels if len(levels) > 1 else levels[0],
                name=state.segmentation,
                affine=affine,
                cache=NAPARI_DASK_CACHE_ENABLED,
                colormap=DirectLabelColormap(color_dict=color_dict),
                multiscale=len(levels) > 1,
                opacity=min(1.0, max(0.0, float(state.opacity))),
                blending="translucent",
                visible=True,
                metadata={
                        "spatialdata_label_key": label_key,
                        "logical_segmentation": segmentation.logical_key,
                        "cell_type_source": state.segmentation,
                },
            )
            registry.register_layer(identity, layer)
            state.layer_name = str(layer.name)
            state.label_key = label_key
            # Paired cell-type layers are constructed directly rather than via
            # ``viewer.add_labels``.  They still need the same post-load
            # colormap invalidation as standalone lazy Labels layers; otherwise
            # napari can render the first slice using stale label colours until
            # a visibility checkbox assigns the colormap a second time.
            self._refresh_cell_type_layer_after_load(state, layer)
            added += 1
        if added:
            self._remove_paired_anchor()
            registry.repair_order()
        return added

    def _set_paired_cell_type_segmentation(self, segmentation: str) -> None:
        states = self._paired_cell_type_states()
        previous = {ds: list(items) for ds, items in self._paired_selected_cells.items()}
        self._clear_paired_cell_selections()
        for state in states:
            state.segmentation = str(segmentation)
            self._load_cell_type_data(state, state.segmentation)
        self._synchronize_paired_cell_type_schemes(states)
        available = tuple(
            state
            for state in states
            if (
                state.assignments.get(state.segmentation) is not None
                and self._paired_segmentation_for_cell_type(
                    state.dataset,
                    state.segmentation,
                )
                is not None
            )
        )
        if not available or (len(available) != len(states) and getattr(cell_type_source(states[0].segmentation), "method", "") != "pciseq"):
            self._clear_paired_cell_type_layers()
            self._set_status(
                f"Both datasets need matching labels and cell-type annotations "
                f"for {segmentation}."
            )
            return
        self._synchronize_paired_cell_type_schemes(available)
        self._publish_cell_type_levels()
        for state in available:
            shape = self._inspection_shape(state.dataset)
            gdf = self._paired_session.sdata[state.dataset].shapes.get(shape)
            if gdf is not None:
                for _cell_id, geometry in previous.get(state.dataset, []):
                    match = self._match_inspection_geometry(gdf, geometry)
                    if match is not None:
                        self._add_paired_cell_selection(state.dataset, *match)
        if available[0].kind:
            self._apply_paired_cell_type_layers(available)
            self._populate_paired_cell_type_panel(available)

    def _set_paired_cell_type_kind(self, kind: str) -> None:
        states = self._paired_cell_type_states()
        available: list[CellTypeOverlayState] = []
        for state in states:
            state.kind = str(kind)
            if (
                self._load_cell_type_data(state, state.segmentation)
                and self._paired_segmentation_for_cell_type(
                    state.dataset,
                    state.segmentation,
                )
                is not None
            ):
                available.append(state)
        if not available or (len(available) != len(states) and getattr(cell_type_source(states[0].segmentation), "method", "") != "pciseq"):
            self._clear_paired_cell_type_layers()
            self._set_status(
                "Both paired datasets need a matching materialized mask and "
                "cell-type annotations for this source."
            )
            return
        if any(kind not in state.schemes.get(state.segmentation, {}) for state in available):
            self._publish_cell_type_levels()
            return
        self._synchronize_paired_cell_type_schemes(tuple(available))
        added = self._apply_paired_cell_type_layers(tuple(available))
        self._populate_paired_cell_type_panel(tuple(available))
        if any(self._paired_selected_cells.values()):
            self._update_paired_cell_info_overlay()
        if added == len(states):
            self._set_status(
                f"Applied {kind} cell-type colouring to both paired datasets."
            )
        else:
            self._set_status(
                f"Cell-type colouring loaded for {added} of {len(states)} paired datasets."
            )

    def set_cell_type_segmentation(self, dataset_name: str, segmentation: str):
        if self._paired_session is not None:
            self._set_paired_cell_type_segmentation(segmentation)
            states = self._paired_cell_type_states()
            self._sync_umap_from_cell_types(
                segmentation, (states[0].kind or None) if states else None
            )
            return
        state = self._cell_type_state(dataset_name)
        previous = list(self._selected_cells.get(state.dataset, []))
        self._cell_type_generation += 1
        token = self._task_cancel_events.get("cell-types")
        if token is not None:
            token.set()
        self._remove_layers_by_prefix(layer_name_prefix(state.dataset, "cell_types"))
        state.layer_name = None
        state.segmentation = str(segmentation)
        self._invalidate_cell_inspection(state.dataset)
        if not self._load_cell_type_data(state, state.segmentation):
            self._set_status(
                f"{state.dataset}: no cell-type annotations for {state.segmentation} segmentation."
            )
            if self._cell_type_widget is not None:
                self._cell_type_widget.set_dataset(state.dataset)
            return
        self._publish_cell_type_levels()
        shape_key = self._inspection_shape(state.dataset)
        gdf = self._active_sdata.shapes.get(shape_key) if shape_key else None
        if gdf is not None:
            for entry in previous:
                geometry = entry.get("geometry")
                if geometry is not None:
                    match = self._match_inspection_geometry(gdf, geometry)
                    if match is not None:
                        self._add_cell_selection(state.dataset, *match)
        self._refresh_cell_selection_annotations(state.dataset)
        # Re-colour for the new segmentation only when a level is already active.
        if state.kind:
            self._populate_cell_type_panel(state)
            self._start_cell_type_overlay_build(state)
        self._sync_umap_from_cell_types(state.segmentation, state.kind or None)

    def set_cell_type_kind(self, dataset_name: str, kind: str):
        if self._paired_session is not None:
            self._set_paired_cell_type_kind(kind)
            states = self._paired_cell_type_states()
            self._sync_umap_from_cell_types(
                states[0].segmentation if states else None, kind
            )
            return
        state = self._cell_type_state(dataset_name)
        state.kind = str(kind)
        if not self._load_cell_type_data(state, state.segmentation):
            self._set_status(
                f"{state.dataset}: no cell-type annotations for {state.segmentation} segmentation."
            )
            if self._cell_type_widget is not None:
                self._cell_type_widget.set_dataset(state.dataset)
            return
        if kind not in state.schemes.get(state.segmentation, {}):
            self._publish_cell_type_levels()
            return
        self._populate_cell_type_panel(state)
        self._start_cell_type_overlay_build(state)
        self._refresh_cell_selection_annotations(state.dataset)
        self._sync_umap_from_cell_types(state.segmentation, state.kind)

    def set_cell_type_visible(self, dataset_name: str, label: str, on: bool):
        if self._paired_session is not None:
            for state in self._paired_cell_type_states():
                enabled = state.enabled.get(state.segmentation, {}).get(
                    state.kind or "broad"
                )
                if enabled is None:
                    continue
                if on:
                    enabled.add(str(label))
                else:
                    enabled.discard(str(label))
                self._recolor_cell_type_layer(state)
            self._refresh_umap()
            return
        state = self._cell_type_state(dataset_name)
        enabled = state.enabled.get(state.segmentation, {}).get(state.kind or "broad")
        if enabled is None:
            return
        if on:
            enabled.add(str(label))
        else:
            enabled.discard(str(label))
        self._recolor_cell_type_layer(state)
        self._refresh_umap()

    def set_cell_types_visible(self, dataset_name: str, labels: list[str], on: bool):
        if self._paired_session is not None:
            with self._hold_umap_refresh():
                for label in labels:
                    self.set_cell_type_visible(dataset_name, label, on)
            return
        state = self._cell_type_state(dataset_name)
        enabled = state.enabled.get(state.segmentation, {}).get(state.kind or "broad")
        if enabled is None:
            return
        for label in labels:
            if on:
                enabled.add(str(label))
            else:
                enabled.discard(str(label))
        self._recolor_cell_type_layer(state)
        self._refresh_umap()

    def set_all_cell_types_visible(self, dataset_name: str, on: bool):
        if self._paired_session is not None:
            for state in self._paired_cell_type_states():
                seg = state.segmentation
                kind = state.kind or "broad"
                schemes = state.schemes.get(seg)
                scheme = schemes.get(kind) if schemes else None
                if scheme is None:
                    continue
                state.enabled[seg][kind] = set(scheme.order) if on else set()
                self._recolor_cell_type_layer(state)
            self._refresh_umap()
            return
        state = self._cell_type_state(dataset_name)
        seg = state.segmentation
        kind = state.kind or "broad"
        scheme = state.schemes.get(seg, {}).get(kind) if state.schemes.get(seg) else None
        if scheme is None:
            return
        state.enabled[seg][kind] = set(scheme.order) if on else set()
        self._recolor_cell_type_layer(state)
        self._refresh_umap()

    @staticmethod
    def _update_bootstrap_control(widget, state, source, kind):
        control = getattr(widget, "bootstrap_filter", None)
        if control is None:
            return
        assignments = state.assignments.get(source)
        enabled = kind in BOOTSTRAP_PREDICTION_STEMS and (
            assignments is None or kind in getattr(assignments, "bootstrap_scores", {})
        )
        control.set_filter(state.min_bootstrap, enabled)

    def set_cell_type_bootstrap(self, dataset_name, minimum):
        """Filter raw labels in spatial and UMAP views; keep saved calls intact."""
        if dataset_name is None:
            return
        value = float(minimum)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Bootstrap cut-off must be between zero and one")
        states = (self._paired_cell_type_states() if self._paired_session is not None
                  else (self._cell_type_state(dataset_name),))
        for state in states:
            state.min_bootstrap = value
            self._recolor_cell_type_layer(state)
        if self._paired_session is not None:
            self._populate_paired_cell_type_panel(states)
            if states:
                self._update_bootstrap_control(self._cell_type_widget, states[0], states[0].segmentation, states[0].kind)
        elif states[0].kind and states[0].schemes.get(states[0].segmentation):
            self._populate_cell_type_panel(states[0])
        self._publish_cell_type_levels()
        umap_state = self._umap_state()
        if umap_state is not None:
            self._publish_umap_levels(umap_state)
        self._refresh_umap()

    def set_cell_type_opacity(self, dataset_name: str, opacity: float):
        if self._paired_session is not None:
            for state in self._paired_cell_type_states():
                state.opacity = float(opacity)
                layer = (
                    self._get_layer_by_name(state.layer_name)
                    if state.layer_name
                    else None
                )
                if layer is not None:
                    layer.opacity = min(1.0, max(0.0, float(opacity)))
            return
        state = self._cell_type_state(dataset_name)
        state.opacity = float(opacity)
        layer = self._get_layer_by_name(state.layer_name) if state.layer_name else None
        if layer is not None:
            try:
                layer.opacity = min(1.0, max(0.0, float(opacity)))
            except Exception as exc:
                log.debug("Could not set cell-type overlay opacity: %s", exc)

    def _cell_type_color_dict(self, state: CellTypeOverlayState):
        seg = state.segmentation
        kind = state.kind or "broad"
        assignments = state.assignments.get(seg)
        schemes = state.schemes.get(seg)
        if assignments is None or schemes is None:
            return None
        return build_cell_type_color_dict(
            assignments.cell_ids,
            assignments.labels_for(kind, state.min_bootstrap),
            schemes[kind],
            enabled=state.enabled[seg][kind],
        )

    def _recolor_cell_type_layer(self, state: CellTypeOverlayState) -> bool:
        """Recolour the existing overlay in place (tick/show-all changes)."""
        layer = self._get_layer_by_name(state.layer_name) if state.layer_name else None
        if layer is None:
            return False
        color_dict = self._cell_type_color_dict(state)
        if color_dict is None:
            return False
        try:
            layer.colormap = DirectLabelColormap(color_dict=color_dict)
        except Exception as exc:
            log.debug("Cell-type overlay recolour failed: %s", exc)
            return False
        return True

    @staticmethod
    def _reapply_labels_colormap_after_first_slice(layer, recolor) -> None:
        """Run ``recolor`` once napari has displayed a lazy Labels layer's first slice.

        With async slicing (napari 0.7) a large multiscale Labels layer receives
        its first slice after the DirectLabelColormap given to ``add_labels`` was
        installed, so it draws blank until the colormap is assigned again; once
        re-assigned it stays correct across later slices and zoom levels. Such
        layers do not emit ``loaded``, so key off the first ``set_data`` (one per
        applied slice). Callers recolour immediately as well, which covers a
        slice that landed before this hook was connected.
        """
        set_data = getattr(getattr(layer, "events", None), "set_data", None)
        if set_data is None:
            return

        def on_set_data(_event=None):
            try:
                set_data.disconnect(on_set_data)
            except Exception:
                pass
            # Let napari's own vispy handler upload the slice first.
            QTimer.singleShot(0, recolor)

        set_data.connect(on_set_data)

    def _refresh_cell_type_layer_after_load(self, state: CellTypeOverlayState, layer) -> None:
        """Re-apply a new direct colormap after napari finishes its first slice.

        With large lazy Labels layers, napari can finish the initial dask slice
        after the DirectLabelColormap supplied to ``add_labels`` was installed.
        The canvas then remains blank until a checkbox change assigns another
        colormap. Re-applying it once immediately and once after ``loaded`` makes
        the first Broad/Fine click visible without user interaction.
        """

        def refresh_if_current():
            current = self._get_layer_by_name(state.layer_name) if state.layer_name else None
            if self._paired_session is not None:
                registry = self._paired_registry
                identity = (
                    registry.identity_for_layer(layer)
                    if registry is not None
                    else None
                )
                expected_identity = LayerIdentity(
                    state.dataset,
                    "cell_types",
                    state.segmentation,
                )
                is_active = (
                    self.active_dataset == "PAIRED"
                    and identity == expected_identity
                )
            else:
                is_active = self.active_dataset == state.dataset
            if not is_active or current is not layer:
                return
            self._recolor_cell_type_layer(state)
            try:
                layer.refresh()
            except Exception as exc:
                log.debug("Could not refresh cell-type overlay after load: %s", exc)
            self._force_canvas_redraw()

        # This also handles eager/in-memory layers, for which no later loaded
        # transition may be emitted by a headless or model-only viewer.
        refresh_if_current()
        # napari 0.7's async slicing never emits ``loaded`` for these layers, so
        # also re-apply once the first slice has actually been displayed.
        self._reapply_labels_colormap_after_first_slice(layer, refresh_if_current)

        loaded_event = getattr(getattr(layer, "events", None), "loaded", None)
        if loaded_event is None:
            return

        def on_loaded(_event=None):
            if not bool(getattr(layer, "loaded", True)):
                return
            try:
                loaded_event.disconnect(on_loaded)
            except Exception:
                pass
            QTimer.singleShot(0, refresh_if_current)

        # Subscribe even when ``loaded`` is currently true.  A lazy layer starts
        # in that state, then the canvas can request its first slice and drive a
        # true -> false -> true transition only after this method returns.
        loaded_event.connect(on_loaded, ref=False)

    def _ensure_label_key_for_segmentation(
        self,
        segmentation: str,
        *,
        cancel_check=None,
        expected_dataset: str | None = None,
    ) -> str:
        """Resolve (loading/rasterizing if needed) the mask label key for a source.

        ``segmentation`` is a cell-type source key; the mask it colours is resolved
        via :meth:`_mask_shape_key_for_source`. An externally-authored label mask
        (no viewer cache marker) is trusted -- its pixel ids are already the
        instance keys. A viewer-built ``<shape>_labels`` cache is reused only when
        it has the current marker; a stale or markerless legacy cache (v1 used
        positional ``id+1``) is rebuilt so raster pixels match the instance keys
        the cell-type overlay joins on.
        """
        self._raise_if_task_cancelled(cancel_check, expected_dataset)
        if self._active_sdata is None:
            raise RuntimeError("No active dataset.")
        shape_key = self._mask_shape_key_for_source(segmentation)
        if shape_key is None:
            shapes_sdata = self._read_shapes_from_store()
            if shapes_sdata is not None:
                for key, value in shapes_sdata.shapes.items():
                    self._active_sdata.shapes[key] = value
            shape_key = self._mask_shape_key_for_source(segmentation)
        if shape_key is None:
            raise KeyError(f"No segmentation mask for cell-type source '{segmentation}' in this dataset.")
        label_key = self._label_key_for_shape_key(shape_key)
        if shape_key not in self._active_sdata.shapes:
            shapes_sdata = self._read_shapes_from_store()
            if shapes_sdata is not None:
                for key, value in shapes_sdata.shapes.items():
                    self._active_sdata.shapes[key] = value
        if (
            not self.args.overwrite_labels
            and (label_key in self._active_sdata.labels or self._refresh_label_key_from_store(label_key))
        ):
            # An exact-name label is upstream-authored and can be trusted without
            # our private marker. A generated ``*_labels`` element cannot: old
            # viewer releases wrote precisely that name with positional ids.
            exact_external_label = label_key == shape_key
            if exact_external_label or self._label_cache_is_complete(label_key, shape_key):
                return label_key
        return self.ensure_label_for_shape_key(
            shape_key,
            cancel_check=cancel_check,
            expected_dataset=expected_dataset,
        )

    def _start_cell_type_overlay_build(self, state: CellTypeOverlayState):
        """Build (off the GUI thread) and draw the filled cell-type Labels layer."""
        seg = state.segmentation
        kind = state.kind or "broad"
        metadata = self._transcript_source_metadata(state.dataset, seg) if getattr(cell_type_source(seg), "method", "") == "pciseq" else None
        analysis_id = (metadata or {}).get("analysis_id", "")
        task_key = (state.dataset, seg, kind, analysis_id)
        cancel_token = self._begin_task_token("cell-types", task_key)
        if cancel_token is None:
            self._set_status(f"{state.dataset}: that cell-type overlay is already being prepared.")
            return
        self._cell_type_generation += 1
        generation = self._cell_type_generation
        self._set_status(f"{state.dataset}: colouring {seg} masks by {kind} cell type...")

        def compute():
            with self._store_io_slots:
                self._raise_if_task_cancelled(cancel_token.is_set, state.dataset)
                label_key = self._ensure_label_key_for_segmentation(
                    seg,
                    cancel_check=cancel_token.is_set,
                    expected_dataset=state.dataset,
                )
                label_levels, napari_affine = self._build_cellpose_label_display(
                    label_key,
                    cancel_check=cancel_token.is_set,
                    expected_dataset=state.dataset,
                )
            return {"label_key": label_key, "label_levels": label_levels, "napari_affine": napari_affine,
                    "source_key": seg, "analysis_id": analysis_id}

        if thread_worker is None:
            try:
                payload = compute()
            except Exception as exc:
                self._handle_cell_type_error(generation, exc, cancel_token)
                return
            self._apply_cell_type_layer(generation, state, payload, cancel_token)
            return

        worker = thread_worker(compute)()
        worker.returned.connect(
            lambda payload, gen=generation, st=state, token=cancel_token: self._apply_cell_type_layer(
                gen, st, payload, token
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, token=cancel_token: self._handle_cell_type_error(
                gen, exc, token
            )
        )
        self._cell_type_worker = worker
        worker.start()

    def _apply_cell_type_layer(
        self,
        generation: int,
        state: CellTypeOverlayState,
        payload: dict,
        token: Event | None = None,
    ):
        if token is not None:
            self._finish_task_token("cell-types", token)
        if (
            generation != self._cell_type_generation
            or self.active_dataset != state.dataset
            or payload.get("source_key", state.segmentation) != state.segmentation
            or (token is not None and token.is_set())
        ):
            return
        if getattr(cell_type_source(state.segmentation), "method", "") == "pciseq":
            metadata = self._transcript_source_metadata(state.dataset, state.segmentation)
            if metadata is None or payload.get("analysis_id", "") != metadata["analysis_id"]:
                return
        self._cell_type_worker = None
        if self._active_sdata is None:
            return
        label_levels = payload["label_levels"]
        label_key = str(payload["label_key"])
        if not label_levels:
            self._set_status(f"{state.dataset} cell-type overlay failed: labels[{label_key}] has no 2D levels.")
            return
        color_dict = self._cell_type_color_dict(state)
        if color_dict is None:
            return
        label_data = label_levels if len(label_levels) > 1 else label_levels[0]
        name = self._cell_type_layer_name(state.dataset, state.segmentation)
        self._remove_layers_by_prefix(layer_name_prefix(state.dataset, "cell_types"))
        layer = self.viewer.add_labels(
            label_data,
            name=name,
            affine=payload["napari_affine"],
            cache=NAPARI_DASK_CACHE_ENABLED,
            colormap=DirectLabelColormap(color_dict=color_dict),
            multiscale=len(label_levels) > 1,
            opacity=min(1.0, max(0.0, float(state.opacity))),
            blending="translucent",
            visible=True,
        )
        # The cell-type fill must sit beneath the transcript points so it never
        # occludes them (add_labels drops it on top of the stack by default).
        self._send_cell_types_below_transcripts(layer)
        state.layer_name = name
        state.label_key = label_key
        self._refresh_cell_type_layer_after_load(state, layer)
        assignments = state.assignments.get(state.segmentation)
        kind = state.kind or "broad"
        n_shown = len(state.enabled[state.segmentation][kind])
        n_cells = 0 if assignments is None else int(len(assignments.cell_ids))
        self._set_status(
            f"{state.dataset}: filled {state.segmentation} masks by {kind} cell type "
            f"({n_shown} types shown, {n_cells:,} annotated cells)."
        )
        self._schedule_canvas_visibility_repair(state.dataset)
        log.info(
            "[%s] Cell-type overlay label=%s seg=%s kind=%s types_shown=%s cells=%s levels=%s",
            state.dataset, label_key, state.segmentation, kind, n_shown, n_cells, len(label_levels),
        )

    def _handle_cell_type_error(
        self, generation: int, exc, token: Event | None = None
    ):
        if token is not None:
            self._finish_task_token("cell-types", token)
        if generation != self._cell_type_generation:
            return
        self._cell_type_worker = None
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        self._set_status(f"Cell-type overlay failed: {message}")
        log.error("Cell-type overlay failed: %s", message)

    def close_cell_type_overlay(self, dataset_name: str):
        if self._paired_session is not None and self._paired_registry is not None:
            self._clear_paired_cell_type_layers()
            if self._cell_type_widget is not None:
                self._cell_type_widget.set_dataset("MERSCOPE")
            self._set_status(
                "Removed cell-type colouring from both paired datasets."
            )
            return
        state = self._cell_type_state(dataset_name)
        token = self._task_cancel_events.get("cell-types")
        if token is not None:
            token.set()
            self._finish_task_token("cell-types", token)
        self._cell_type_generation += 1  # cancel any in-flight build
        self._cell_type_worker = None
        self._remove_layers_by_prefix(layer_name_prefix(state.dataset, "cell_types"))
        state.layer_name = None
        if self._cell_type_widget is not None and self._cell_type_widget.dataset == state.dataset:
            self._cell_type_widget.set_dataset(state.dataset)
        self._set_status(f"{state.dataset}: removed cell-type colouring.")

    def _source_levels(self, dataset: str, source: str) -> dict[str, str]:
        state = self._cell_type_state(dataset)
        assignments = state.assignments.get(source)
        if getattr(cell_type_source(source), "method", "") == "pciseq":
            metadata = self._transcript_source_metadata(dataset, source)
            if metadata is None:
                return {}
            if assignments is None or getattr(assignments, "analysis_id", "") != metadata["analysis_id"]:
                assignments = None
                state.available_levels.pop(source, None)
        if assignments is not None:
            keys = assignments.levels or {"broad": None, "fine": None}
            return {key: CELL_TYPE_LEVEL_LABELS[key] for key in keys}
        if source not in state.available_levels:
            cfg = self.datasets.get(dataset)
            state.available_levels[source] = cell_type_levels(getattr(cfg, "zarr_path", None), source)
        return state.available_levels[source]

    def _publish_cell_type_levels(self):
        states = (self._paired_cell_type_states() if self._paired_session is not None
                  else (self._cell_type_state(self.active_dataset),))
        if not states:
            return
        levels = dict(self._source_levels(states[0].dataset, states[0].segmentation))
        for state in states[1:]:
            other = self._source_levels(state.dataset, state.segmentation)
            if getattr(cell_type_source(state.segmentation), "method", "") == "pciseq":
                levels.update(other)
            else:
                levels = {key: label for key, label in levels.items() if key in other}
        for state in states:
            if state.kind and state.kind not in levels:
                state.kind = next(iter(levels), "")
        widget = self._cell_type_widget
        if widget is not None and hasattr(widget, "set_levels_available"):
            widget.set_levels_available(levels)
            self._update_bootstrap_control(widget, states[0], states[0].segmentation, states[0].kind)

    def _publish_umap_levels(self, state):
        levels = {}
        for view in state.views.values():
            if view.available_sources.get(state.source):
                levels.update(self._source_levels(view.dataset, state.source))
        if state.colour_by != "statistic" and state.colour_by not in levels:
            state.colour_by = next(iter(levels), "broad")
        widget = self._umap_widget
        if widget is not None and hasattr(widget, "set_colour_levels"):
            widget.set_colour_levels(levels, state.colour_by)
            first_view = next(iter(state.views.values()), None)
            if first_view is not None:
                self._update_bootstrap_control(widget, self._cell_type_state(first_view.dataset), state.source, state.colour_by)

    def _publish_cell_type_options(self):
        """Refresh the cell-type panel for the active dataset (on dataset load)."""
        if self.active_dataset is None:
            return
        if self._paired_session is not None:
            available_by_platform = {
                platform: {
                    source.key: (
                        bool(self._source_levels(platform, source.key))
                        and self._paired_segmentation_for_cell_type(
                            platform,
                            source.key,
                        )
                        is not None
                    )
                    for source in CELL_TYPE_SOURCES
                }
                for platform in ("MERSCOPE", "XENIUM")
            }
            available = {
                source.key: (any if getattr(source, "method", "") == "pciseq" else all)(
                    available_by_platform[platform][source.key]
                    for platform in ("MERSCOPE", "XENIUM")
                )
                for source in CELL_TYPE_SOURCES
            }
            states = self._paired_cell_type_states()
            for state in states:
                state.layer_name = None
                state.kind = ""
                if available.get(state.segmentation) is False:
                    state.segmentation = next(
                        (key for key, present in available.items() if present),
                        state.segmentation,
                    )
                self._start_cell_annotation_prefetch(state, available)
            widget = self._cell_type_widget
            if widget is None:
                return
            widget.set_dataset("MERSCOPE")
            widget.set_segmentation_available(available)
            self._publish_cell_type_levels()
            if any(available.values()):
                widget.set_status(
                    "Choose a stored cell-type level to colour the available paired dataset masks."
                )
            else:
                widget.set_status(
                    "No cell-type annotation sources are available for this pair."
                )
            return
        session = self._dataset_sessions.get(self.active_dataset)
        if session is not None:
            available = dict(session.cell_type_available)
        else:
            cfg = self.datasets.get(self.active_dataset)
            zarr_path = getattr(cfg, "zarr_path", None)
            available = {
                source.key: (
                    zarr_path is not None
                    and bool(cell_type_levels(zarr_path, source.key))
                )
                for source in CELL_TYPE_SOURCES
            }
        pciseq_reason = self._unsupported_tool_reason(self.active_dataset, "pciseq")
        if pciseq_reason is not None:
            for source in CELL_TYPE_SOURCES:
                if getattr(source, "method", "") == "pciseq":
                    available[source.key] = False
        state = self._cell_type_state(self.active_dataset)
        # The previous overlay layer (if any) was dropped by _clear_layers().
        state.layer_name = None
        state.kind = ""
        if available.get(state.segmentation) is False:
            state.segmentation = next((s for s, ok in available.items() if ok), state.segmentation)
        self._start_cell_annotation_prefetch(state, available)

        widget = self._cell_type_widget
        if widget is None:
            return
        widget.set_dataset(self.active_dataset)
        widget.set_segmentation_available(available)
        if hasattr(widget, "set_source_tooltip"):
            widget.set_source_tooltip(pciseq_reason or "")
        self._publish_cell_type_levels()
        if any(available.values()):
            status = "Choose a stored cell-type level to colour the masks."
        else:
            status = "No stored cell-type annotations in this dataset."
        widget.set_status(f"{status} {pciseq_reason}" if pciseq_reason else status)

    # -- UMAP view ----------------------------------------------------------
    def _umap_state(self) -> CellUmapState | None:
        """UMAP state for the active dataset, or for both stores of a pair."""
        if self.active_dataset is None:
            return None
        if self._paired_session is not None:
            dataset = "PAIRED"
            view_names = ("MERSCOPE", "XENIUM")
        else:
            dataset = str(self.active_dataset).upper()
            view_names = (dataset,)
        store_path = tuple(self._umap_store_path(name) for name in view_names)
        state = self._umap_state_obj
        if state is None or state.dataset != dataset or state.store_path != store_path:
            state = CellUmapState(
                dataset=dataset,
                store_path=store_path,
                views={name: UmapView(dataset=name) for name in view_names},
            )
            self._umap_state_obj = state
        return state

    def _umap_store_path(self, dataset: str) -> str | None:
        cfg = self.datasets.get(str(dataset).upper())
        zarr_path = getattr(cfg, "zarr_path", None)
        return str(Path(zarr_path).expanduser().absolute()) if zarr_path is not None else None

    @staticmethod
    def _umap_panel_key(state: CellUmapState, view: UmapView) -> str:
        """The UMAP window panel showing ``view`` (``""`` when standalone)."""
        return view.dataset if state.paired else ""

    @staticmethod
    def _umap_view_for_panel(state: CellUmapState, key: str) -> UmapView | None:
        if not state.paired:
            return state.primary
        return state.views.get(str(key))

    @staticmethod
    def _umap_statistic_source(state: CellUmapState) -> str | None:
        """The cell-type source whose cells carry the per-cell statistics."""
        if not state.statistics_available:
            return None
        shape_key = getattr(state, "statistics_shape_key", None) or CELLPOSE_SHAPE_KEY
        for source in CELL_TYPE_SOURCES:
            if state.available_sources.get(source.key) and statistic_joins_source(
                source.key, shape_key
            ):
                return source.key
        return None

    def _umap_view_sources(self, state: CellUmapState, view: UmapView) -> dict[str, bool]:
        """Which cell-type sources ``view``'s store can show a UMAP for."""
        if not state.paired:
            session = self._dataset_sessions.get(view.dataset)
            if session is not None:
                return dict(session.umap_available)
        zarr_path = getattr(self.datasets.get(view.dataset), "zarr_path", None)
        available = {}
        for source in CELL_TYPE_SOURCES:
            ok = (
                zarr_path is not None
                and cell_umap_available(zarr_path, source.key)
            )
            if ok and state.paired:
                # A pair shows the aligned, materialized masks only.
                ok = self._paired_segmentation_for_cell_type(view.dataset, source.key) is not None
            available[source.key] = bool(ok)
        return available

    def _publish_umap_options(self):
        """Point the UMAP tab (and an open window) at the active dataset or pair."""
        widget = self._umap_widget
        self._umap_displayed_keys = {}
        self._reset_umap_roi_views()
        state = self._umap_state()
        if state is None:
            if widget is not None:
                widget.set_sources({}, None)
                widget.set_statistic_options([], [], False)
                widget.set_controls_enabled(False)
                widget.set_status("Load a dataset to view its UMAP.")
            if self._umap_window is not None:
                self._umap_window.hide()
            return

        for view in state.views.values():
            view.available_sources = self._umap_view_sources(state, view)
        available = {
            source.key: any(
                view.available_sources.get(source.key, False)
                for view in state.views.values()
            )
            for source in CELL_TYPE_SOURCES
        }
        channels: list[str] = []
        statistics: list[str] = []
        stats_ok = False
        session = None if state.paired else self._dataset_sessions.get(state.dataset)
        if session is not None:
            channels = list(session.cellpose_channels)
            statistics = list(session.cellpose_statistics)
            stats_ok = bool(session.cellpose_values_available)
            quantification = getattr(session, "quantification", None)
            state.statistics_shape_key = (
                quantification.shape_key if quantification is not None else CELLPOSE_SHAPE_KEY
            )
        state.available_sources = available
        set_note = getattr(widget, "set_statistic_mask", None) if widget is not None else None
        if callable(set_note):
            set_note(state.statistics_shape_key)
        state.statistics_available = bool(stats_ok and channels and statistics)
        if not state.statistics_available:
            channels, statistics = [], []
        stat_source = self._umap_statistic_source(state)

        if not available.get(state.source, False):
            preferred = self._cell_type_state(state.primary.dataset).segmentation
            state.source = (
                preferred
                if available.get(preferred, False)
                else next((key for key, ok in available.items() if ok), state.source)
            )
        if widget is not None:
            mode, channel, statistic, colormap = widget.current_colour()
            state.colour_by = mode
            state.colormap = colormap or state.colormap
            state.channel = channel if channel in channels else ""
            state.statistic = statistic if statistic in statistics else ""
        if state.colour_by == "statistic":
            if stat_source is None:
                state.colour_by = "broad"
            else:
                state.source = stat_source
        if state.statistics_available:
            state.channel = state.channel or (
                "DAPI" if "DAPI" in channels else channels[0]
            )
            state.statistic = state.statistic or (
                "median" if "median" in statistics else statistics[0]
            )

        self._publish_umap_levels(state)
        if widget is not None:
            widget.set_sources(available, state.source)
            widget.set_statistic_options(channels, statistics, stat_source is not None)
            widget.set_selection(
                source=state.source,
                colour_by=state.colour_by,
                channel=state.channel,
                statistic=state.statistic,
                colormap=state.colormap,
            )
            widget.set_controls_enabled(any(available.values()))
            if not any(available.values()):
                widget.set_status(
                    "Neither paired dataset has a cell-type clustering table, so no UMAP."
                    if state.paired
                    else "This dataset has no cell-type clustering tables, so no UMAP."
                )
            elif state.paired:
                widget.set_status(
                    "Paired UMAPs: MERSCOPE above, Xenium below. Per-cell statistics "
                    "are unavailable for pairs."
                )
            else:
                widget.set_status("")
        self._refresh_umap()

    def _ensure_umap_window(self) -> UmapWindow | None:
        if self._umap_window is not None:
            return self._umap_window
        parent = getattr(getattr(self.viewer, "window", None), "_qt_window", None)
        if not isinstance(parent, QWidget):
            parent = None
        try:
            window = UmapWindow(parent)
        except Exception as exc:
            log.warning("Could not create the UMAP window: %s", exc)
            return None
        window.panel_point_clicked.connect(self._on_umap_point_clicked)
        window.panel_lasso_completed.connect(self._on_umap_lasso_completed)
        window.visibility_changed.connect(self._on_umap_window_visibility_changed)
        window.roi_clear_requested.connect(self.clear_umap_roi)
        window.set_point_radius(self._umap_point_radius)
        window.set_lasso_mode(self._umap_lasso_armed)
        self._umap_window = window
        return window

    def _on_umap_window_visibility_changed(self, visible: bool):
        if self._umap_widget is not None:
            self._umap_widget.set_window_open(bool(visible))

    def set_umap_window_visible(self, visible: bool):
        """Open (and refresh) or hide the floating UMAP window."""
        if not visible:
            if self._umap_window is not None:
                self._umap_window.hide()
            return
        window = self._ensure_umap_window()
        if window is None:
            if self._umap_widget is not None:
                self._umap_widget.set_window_open(False)
            return
        window.show()
        window.raise_()
        self._refresh_umap()

    def set_umap_source(self, source: str):
        state = self._umap_state()
        if state is None:
            return
        state.source = str(source)
        if state.colour_by == "statistic" and not statistic_joins_source(
            state.source, state.statistics_shape_key
        ):
            state.colour_by = "broad"
            if self._umap_widget is not None:
                self._umap_widget.set_selection(colour_by="broad")
                self._umap_widget.set_status(
                    "Per-cell statistics only colour the Cellpose UMAP, so the "
                    "UMAP is now coloured by broad cell type."
                    if state.statistics_shape_key == CELLPOSE_SHAPE_KEY
                    else f"Per-cell statistics only colour the UMAP of the "
                    f"{state.statistics_shape_key} masks, so the UMAP is now coloured "
                    "by broad cell type."
                )
        self._publish_umap_levels(state)
        self._refresh_umap()

    def set_umap_colour(
        self, colour_by: str, channel: str = "", statistic: str = "", colormap: str = ""
    ):
        state = self._umap_state()
        if state is None:
            return
        state.colour_by = str(colour_by)
        state.channel = str(channel or state.channel)
        state.statistic = str(statistic or state.statistic)
        state.colormap = str(colormap or state.colormap)
        if state.colour_by == "statistic":
            stat_source = self._umap_statistic_source(state)
            if stat_source is None:
                state.colour_by = "broad"
                if self._umap_widget is not None:
                    self._umap_widget.set_selection(colour_by="broad")
                    self._umap_widget.set_status(
                        "Per-cell statistics are unavailable for paired datasets."
                        if state.paired
                        else "Per-cell statistics need the Cellpose quantification and "
                        "the Cellpose clustering, which this dataset lacks."
                        if state.statistics_shape_key == CELLPOSE_SHAPE_KEY
                        else "Per-cell statistics need a clustering of the "
                        f"{state.statistics_shape_key} masks, which this dataset lacks."
                    )
            elif state.source != stat_source:
                state.source = stat_source
                if self._umap_widget is not None:
                    self._umap_widget.set_selection(source=stat_source)
                    self._umap_widget.set_status(
                        "Per-cell statistics are measured on the Cellpose masks, so "
                        "the UMAP now shows the Cellpose clustering."
                        if state.statistics_shape_key == CELLPOSE_SHAPE_KEY
                        else "Per-cell statistics are measured on the "
                        f"{state.statistics_shape_key} masks, so the UMAP now shows "
                        f"the {cell_type_source_label(stat_source)} clustering."
                    )
        self._publish_umap_levels(state)
        self._refresh_umap()

    def set_umap_point_size(self, radius_px: float):
        self._umap_point_radius = float(radius_px)
        if self._umap_window is not None:
            self._umap_window.set_point_radius(self._umap_point_radius)

    def _umap_follows_other_tabs(self) -> bool:
        widget = self._umap_widget
        return widget is None or bool(widget.follow_other_tabs)

    def _sync_umap_from_cell_types(self, segmentation: str | None, kind: str | None):
        """Mirror a Cell type labels source/level click in the UMAP."""
        if not self._umap_follows_other_tabs():
            return
        state = self._umap_state()
        if state is None:
            return
        if segmentation and state.available_sources.get(str(segmentation), False):
            state.source = str(segmentation)
        if kind in CELL_TYPE_LEVEL_LABELS:
            state.colour_by = str(kind)
        elif state.colour_by == "statistic" and not statistic_joins_source(
            state.source, state.statistics_shape_key
        ):
            state.colour_by = "broad"
        self._publish_umap_levels(state)
        if self._umap_widget is not None:
            self._umap_widget.set_selection(source=state.source, colour_by=state.colour_by)
        self._refresh_umap()

    def _sync_umap_from_statistic(self, channel: str, statistic: str, colormap: str):
        """Mirror a Per cell statistics overlay load in the UMAP."""
        if not self._umap_follows_other_tabs():
            return
        state = self._umap_state()
        if state is None:
            return
        stat_source = self._umap_statistic_source(state)
        if stat_source is None:
            return
        state.source = stat_source
        state.colour_by = "statistic"
        state.channel = str(channel)
        state.statistic = str(statistic)
        state.colormap = str(colormap)
        if self._umap_widget is not None:
            self._umap_widget.set_selection(
                source=state.source,
                colour_by="statistic",
                channel=state.channel,
                statistic=state.statistic,
                colormap=state.colormap,
            )
        self._refresh_umap()

    def _hold_umap_refresh(self):
        """Context manager: coalesce UMAP refreshes into one on exit."""
        controller = self

        class _Hold:
            def __enter__(self):
                controller._umap_refresh_hold += 1

            def __exit__(self, *_exc):
                controller._umap_refresh_hold -= 1
                if controller._umap_refresh_hold == 0 and controller._umap_refresh_pending:
                    controller._umap_refresh_pending = False
                    controller._refresh_umap()

        return _Hold()

    def _refresh_umap(self):
        """Redraw the open UMAP window, loading whatever it still needs."""
        # Also reached from shared cell-type/selection paths, so tolerate a
        # controller whose UMAP view was never set up.
        if getattr(self, "_umap_refresh_hold", 0):
            self._umap_refresh_pending = True
            return
        window = getattr(self, "_umap_window", None)
        if window is None or not window.isVisible():
            return
        state = self._umap_state()
        if state is None:
            self._umap_displayed_keys = {}
            window.set_panel_keys(("",))
            window.panel().set_message("UMAP", "Load a dataset to view its UMAP.")
            return
        window.set_panel_keys(
            self._umap_panel_key(state, view) for view in state.views.values()
        )
        source = state.source
        label = cell_type_source_label(source)
        if getattr(cell_type_source(source), "method", "") == "pciseq":
            for view in state.views.values():
                identity = (self._transcript_source_metadata(view.dataset, source) or {}).get("analysis_id", "")
                if view.source_identities.get(source) != identity:
                    view.embeddings.pop(source, None)
                    view.label_cache.clear()
                    view.row_cache.clear()
                    view.roi = None
                    annotations = self._cell_type_state(view.dataset)
                    cached = annotations.assignments.get(source)
                    if cached is None or getattr(cached, "analysis_id", "") != identity:
                        annotations.assignments.pop(source, None)
                    view.source_identities[source] = identity
        needs: dict[str, tuple[bool, bool]] = {}
        for name, view in state.views.items():
            if not view.available_sources.get(source, False):
                continue
            cell_type_state = self._cell_type_state(view.dataset)
            need_embedding = source not in view.embeddings
            need_assignments = source not in cell_type_state.assignments and (
                state.colour_by in CELL_TYPE_LEVEL_LABELS or view.roi is not None
            )
            if need_embedding or need_assignments:
                needs[name] = (need_embedding, need_assignments)
        stat_key = (
            (state.channel, state.statistic)
            if state.colour_by == "statistic" and not state.paired
            else None
        )
        need_statistic = stat_key is not None and stat_key not in state.statistic_values
        if needs or need_statistic:
            for view in state.views.values():
                key = self._umap_panel_key(state, view)
                displayed = self._umap_displayed_keys.get(key)
                if displayed is None or displayed[:2] != (view.dataset, source):
                    self._umap_displayed_keys.pop(key, None)
                    window.panel(key).set_message("UMAP", f"Loading the {label} UMAP…")
            self._start_umap_load(state, source, needs, stat_key if need_statistic else None)
            return

        counts: list[str] = []
        colouring_title = ""
        with self._paired_layer_batch():  # a source change may re-register region layers
            for view in state.views.values():
                drawn = self._draw_umap_view(state, view, window.panel(self._umap_panel_key(state, view)))
                if drawn is not None:
                    counts.append(drawn[0])
                    colouring_title = drawn[1]
        if self._umap_widget is not None and counts:
            note, self._umap_status_note = self._umap_status_note, ""
            self._umap_widget.set_status(
                f"{label}: {' and '.join(counts)}, coloured by {colouring_title}."
                + (f" {note}" if note else "")
            )
        self._refresh_umap_highlights()

    def _draw_umap_view(self, state: CellUmapState, view: UmapView, panel):
        """Draw one view's embedding, colouring and region into its panel.

        Returns ``(cell count text, colouring title)``, or ``None`` when the
        panel shows a message instead of a UMAP.
        """
        source = state.source
        label = cell_type_source_label(source)
        key = self._umap_panel_key(state, view)
        where = f"{view.dataset} " if state.paired else ""
        if not view.available_sources.get(source, False):
            self._umap_displayed_keys.pop(key, None)
            panel.set_message("UMAP", f"{view.dataset} has no {label} clustering table.")
            return None
        embedding = view.embeddings.get(source)
        if embedding is None:
            self._umap_displayed_keys.pop(key, None)
            panel.set_message(
                "UMAP",
                f"The {where}{label} clustering table has no stored UMAP (obsm['X_umap']).",
            )
            return None
        display_key = (view.dataset, source, id(embedding))
        if self._umap_displayed_keys.get(key) != display_key:
            panel.set_embedding(embedding.cell_ids, embedding.coords)
            self._umap_displayed_keys[key] = display_key
        self._sync_roi_to_source(state, view)
        colouring, title, subtitle = self._umap_colouring(state, view, embedding)
        roi = view.roi
        if roi is not None and roi.rows is not None:
            panel.set_colouring(emphasise_rows(colouring, roi.rows), title, subtitle)
        else:
            panel.set_colouring(colouring, title, subtitle)
        panel.canvas.set_roi_polygon(
            roi.polygon if roi is not None and roi.space == "umap" else None
        )
        panel.set_roi_summary(self._umap_roi_summary(state, view, embedding, colouring))
        return f"{len(embedding):,} {where}cells", colouring.title

    def _start_umap_load(
        self,
        state: CellUmapState,
        source: str,
        needs: dict[str, tuple[bool, bool]],
        stat_key: tuple[str, str] | None,
    ):
        """Load missing embeddings/assignments (per view) and a statistic column."""
        identities = {name: (self._transcript_source_metadata(name, source) or {}).get("analysis_id", "")
                      for name in state.views} if getattr(cell_type_source(source), "method", "") == "pciseq" else {}
        load_key = (
            state.dataset,
            state.store_path,
            source,
            tuple(sorted(identities.items())),
            tuple(sorted(needs.items())),
            stat_key,
        )
        if load_key in self._umap_workers:
            return  # the same load is already in flight
        paths = {
            name: getattr(self.datasets.get(name), "zarr_path", None)
            for name in state.views
        }
        stat_path = paths.get(state.primary.dataset)
        stat_quantification = (
            self._dataset_quantification(state.primary.dataset)
            if stat_key is not None and not state.paired
            else None
        )
        stat_table_key = stat_quantification.table_key if stat_quantification is not None else None
        if self._umap_widget is not None:
            self._umap_widget.set_status(f"Loading the {cell_type_source_label(source)} UMAP…")

        def compute():
            result: dict[str, object] = {"views": {}, "source_identities": identities}
            with self._store_io_slots:
                for name, (need_embedding, need_assignments) in needs.items():
                    zarr_path = paths.get(name)
                    entry: dict[str, object] = {}
                    if need_embedding:
                        entry["embedding"] = load_cell_umap(zarr_path, source)
                    if need_assignments:
                        entry["assignments"] = (
                            load_cell_type_assignments(zarr_path, source)
                            if zarr_path is not None
                            else None
                        )
                    result["views"][name] = entry
                if stat_key is not None:
                    try:
                        values = load_cellpose_quantification_values(
                            stat_path, channel=stat_key[0], statistic=stat_key[1],
                            table_key=stat_table_key,
                        )
                        clip = cellpose_value_clip_range(values.values)
                        result["statistic"] = (values.label_ids, values.values, clip)
                    except Exception as exc:
                        result["statistic"] = None
                        result["statistic_error"] = str(exc)
            return result

        def apply(result):
            self._umap_workers.pop(load_key, None)
            self._apply_umap_load(state, source, stat_key, result)

        def handle_error(exc):
            self._umap_workers.pop(load_key, None)
            message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
            log.error("[%s] UMAP load failed: %s", state.dataset, message)
            if self._umap_widget is not None:
                self._umap_widget.set_status(f"UMAP load failed: {message}")

        if thread_worker is None:
            self._umap_workers[load_key] = None
            try:
                result = compute()
            except Exception as exc:
                handle_error(exc)
                return
            apply(result)
            return
        worker = thread_worker(compute)()
        worker.returned.connect(apply)
        worker.errored.connect(handle_error)
        self._umap_workers[load_key] = worker
        worker.start()

    def _apply_umap_load(
        self,
        state: CellUmapState,
        source: str,
        stat_key: tuple[str, str] | None,
        result: dict,
    ):
        if self._umap_state_obj is not state:
            return  # the dataset changed while this was loading
        for name, identity in result.get("source_identities", {}).items():
            latest = (self._transcript_source_metadata(name, source) or {}).get("analysis_id", "")
            if identity != latest:
                return
        for name, entry in dict(result.get("views", {})).items():
            view = state.views.get(name)
            if view is None:
                continue
            if "embedding" in entry:
                view.embeddings[source] = entry["embedding"]
            if "assignments" in entry:
                cell_type_state = self._cell_type_state(view.dataset)
                if source not in cell_type_state.assignments:
                    self._cache_cell_type_data(cell_type_state, source, entry["assignments"])
        if stat_key is not None and "statistic" in result:
            state.statistic_values[stat_key] = result["statistic"]
            if result["statistic"] is None and self._umap_widget is not None:
                self._umap_widget.set_status(
                    f"Could not load {stat_key[0]} {stat_key[1]}: "
                    f"{result.get('statistic_error', 'unknown error')}"
                )
        self._refresh_umap()

    def _umap_scheme(self, state: CellUmapState, view: UmapView, kind: str):
        """The Cell type labels palette for ``view`` (one shared palette per pair).

        A pair's cell-type fill colours both stores from one palette built over
        both stores' labels; building the UMAP's palette the same way keeps each
        type the same colour in both UMAPs and both spatial panes.
        """
        if not state.paired:
            schemes = self._cell_type_state(view.dataset).schemes.get(state.source) or {}
            return schemes.get(kind)
        assignments = [
            self._cell_type_state(other.dataset).assignments.get(state.source)
            for other in state.views.values()
        ]
        present = [item for item in assignments if item is not None]
        if not present:
            return None
        key = (state.source, tuple(id(item) for item in assignments))
        schemes = state.paired_schemes.get(key)
        if schemes is None:
            schemes = build_assignment_color_schemes(present)
            state.paired_schemes = {key: schemes}
        return schemes.get(kind)

    def _umap_colouring(
        self, state: CellUmapState, view: UmapView, embedding: CellUmapEmbedding
    ):
        """Build the colouring, title and subtitle for one view."""
        n = len(embedding)
        source_label = cell_type_source_label(state.source)
        subtitle = f"{source_label} · {n:,} cells · {embedding.table_key}"
        if state.colour_by == "statistic" and not state.paired:
            stat = state.statistic_values.get((state.channel, state.statistic))
            if stat is None:
                values = np.full(n, np.nan, dtype=np.float64)
                clip = None
            else:
                label_ids, all_values, clip = stat
                values = values_for_cell_ids(label_ids, all_values, embedding.cell_ids)
            lut = ensure_colormap(state.colormap).map(
                np.linspace(0.0, 1.0, CELLPOSE_VALUE_BINS, dtype=np.float32)
            )
            title = f"{state.channel} {state.statistic}".strip()
            colouring = continuous_umap_colouring(values, lut, clip=clip, title=title)
            finite = int(np.isfinite(values).sum())
            subtitle = (
                f"{source_label} · {finite:,} of {n:,} cells with a value · "
                f"{state.colormap}"
            )
            return colouring, f"UMAP — {title}", subtitle

        kind = state.colour_by
        scheme = self._umap_scheme(state, view, kind)
        labels = self._umap_labels(state, view, embedding, kind)
        enabled = None
        if self._umap_follows_other_tabs():
            enabled = (
                self._cell_type_state(view.dataset).enabled.get(state.source, {}).get(kind)
            )
        title = CELL_TYPE_LEVEL_LABELS.get(kind, "Cell type")
        colouring = categorical_umap_colouring(
            labels,
            scheme.colors if scheme is not None else {},
            order=scheme.order if scheme is not None else None,
            enabled=enabled,
            title=title,
            missing_label=(
                "Below bootstrap cut-off / no prediction"
                if kind in BOOTSTRAP_PREDICTION_STEMS
                and self._cell_type_state(view.dataset).min_bootstrap > 0 else "Unannotated"
            ),
        )
        if kind in BOOTSTRAP_PREDICTION_STEMS:
            cutoff = self._cell_type_state(view.dataset).min_bootstrap
            subtitle = f"{source_label} · bootstrap ≥ {cutoff:.1%} · stability, not biological probability"
        return colouring, f"UMAP — {title}", subtitle

    def _umap_labels(
        self,
        state: CellUmapState,
        view: UmapView,
        embedding: CellUmapEmbedding,
        kind: str,
    ) -> np.ndarray:
        """Per-row broad/fine labels for the embedding (``None`` = unannotated)."""
        cell_type_state = self._cell_type_state(view.dataset)
        assignments = cell_type_state.assignments.get(state.source)
        cache_key = (state.source, kind, id(assignments), cell_type_state.min_bootstrap)
        labels = view.label_cache.get(cache_key)
        if labels is None:
            if assignments is None:
                labels = np.full(len(embedding), None, dtype=object)
            else:
                labels = labels_for_cell_ids(
                    assignments.cell_ids, assignments.labels_for(kind, cell_type_state.min_bootstrap), embedding.cell_ids
                )
            view.label_cache = {
                k: v for k, v in view.label_cache.items() if k[:2] != cache_key[:2]
            }
            view.label_cache[cache_key] = labels
        return labels

    def _umap_source_shapes(
        self, state: CellUmapState, view: UmapView, source: str | None = None
    ):
        """``(shape key, GeoDataFrame)`` of the masks a source's cells are drawn on."""
        source = state.source if source is None else str(source)
        if state.paired:
            session = self._paired_session
            segmentation = (
                self._paired_segmentation_for_cell_type(view.dataset, source)
                if session is not None
                else None
            )
            if segmentation is None:
                return None, None
            shapes = session.sdata[view.dataset].shapes
            key = segmentation.shape_key
            return key, (shapes[key] if key in shapes else None)
        key = self._mask_shape_key_for_source(source)
        shapes = getattr(self._active_sdata, "shapes", None)
        return key, (shapes[key] if shapes is not None and key in shapes else None)

    def _umap_pick_shapes(self, state: CellUmapState, view: UmapView):
        """``(shape key, GeoDataFrame)`` of the masks spatial clicks select from."""
        if state.paired:
            session = self._paired_session
            segmentation = (
                self._paired_pick_segmentation(view.dataset) if session is not None else None
            )
            if segmentation is None:
                return None, None
            shapes = session.sdata[view.dataset].shapes
            key = segmentation.shape_key
            return key, (shapes[key] if key in shapes else None)
        key = self._cell_inspector_shape_key()
        shapes = getattr(self._active_sdata, "shapes", None)
        return key, (shapes[key] if key is not None and shapes is not None and key in shapes else None)

    def _umap_selected_cells(self, state: CellUmapState, view: UmapView):
        """``(cell id, highlight colour, centroid (y, x))`` for each selected cell."""
        if state.paired:
            selected = []
            for index, (cell_id, geometry) in enumerate(
                self._paired_selected_cells.get(view.dataset, [])
            ):
                try:
                    centroid = geometry.centroid
                    centroid_yx = (float(centroid.y), float(centroid.x))
                except Exception:
                    centroid_yx = None
                color = CELL_HIGHLIGHT_COLORS[index % len(CELL_HIGHLIGHT_COLORS)]
                selected.append((cell_id, color, centroid_yx))
            return selected
        return [
            (entry.get("cell_id"), str(entry.get("color", "#ffffff")), entry.get("centroid_yx"))
            for entry in self._selected_cells.get(view.dataset, [])
        ]

    def _refresh_umap_highlights(self):
        """Ring every cell currently selected in the spatial view(s)."""
        window = getattr(self, "_umap_window", None)
        if window is None or not window.isVisible():
            return
        state = self._umap_state()
        if state is None:
            return
        panel_keys = window.panel_keys()
        for view in state.views.values():
            key = self._umap_panel_key(state, view)
            if key not in panel_keys:
                continue
            panel = window.panel(key)
            embedding = view.embeddings.get(state.source)
            if embedding is None or (self._umap_displayed_keys.get(key) or ())[:2] != (
                view.dataset,
                state.source,
            ):
                panel.set_highlights([])
                continue
            highlights = []
            for cell_id, color, centroid_yx in self._umap_selected_cells(state, view):
                row = self._umap_row_for_selection(state, view, embedding, cell_id, centroid_yx)
                if row >= 0:
                    highlights.append((row, color))
            panel.set_highlights(highlights)

    def _umap_row_for_selection(
        self,
        state: CellUmapState,
        view: UmapView,
        embedding: CellUmapEmbedding,
        cell_id,
        centroid_yx,
    ) -> int:
        """Embedding row of a spatially selected cell, or -1.

        Selections come from the picking masks (normally ProSeg). When the UMAP
        shows a clustering of those same masks the ids join directly; otherwise
        the UMAP cell is the one whose mask contains the selected cell's centroid.
        """
        source_shape, source_gdf = self._umap_source_shapes(state, view)
        pick_shape, _pick_gdf = self._umap_pick_shapes(state, view)
        if pick_shape is not None and pick_shape == source_shape:
            return embedding.row_for_id(cell_id)
        cache_key = (state.source, str(cell_id))
        if cache_key in view.row_cache:
            return int(view.row_cache[cache_key])
        row = -1
        if centroid_yx is not None and source_gdf is not None:
            try:
                picked = pick_cell_at_point(
                    source_gdf, float(centroid_yx[1]), float(centroid_yx[0])
                )
            except Exception as exc:
                log.debug("UMAP selection lookup failed: %s", exc)
                picked = None
            if picked is not None:
                row = embedding.row_for_id(picked[0])
        view.row_cache[cache_key] = row
        return row

    @staticmethod
    def _shape_for_cell_id(gdf, cell_id):
        """Return ``(index label, geometry)`` for a mask id, or None."""
        for key in (cell_id, str(cell_id)):
            try:
                loc = gdf.index.get_loc(key)
            except Exception:
                continue
            if isinstance(loc, slice):
                loc = loc.start
            elif isinstance(loc, np.ndarray):
                hits = np.flatnonzero(loc)
                if hits.size == 0:
                    continue
                loc = int(hits[0])
            return gdf.index[int(loc)], gdf.geometry.iloc[int(loc)]
        return None

    def _umap_cell_to_inspector_cell(self, state: CellUmapState, view: UmapView, cell_id: int):
        """Map a UMAP cell to the picking-mask cell the spatial view selects."""
        source_shape, source_gdf = self._umap_source_shapes(state, view)
        if source_gdf is None:
            return None, f"{source_shape or 'The source'} shapes are not in this dataset."
        found = self._shape_for_cell_id(source_gdf, cell_id)
        if found is None:
            return None, f"Cell {cell_id} has no {source_shape} polygon."
        pick_shape, pick_gdf = self._umap_pick_shapes(state, view)
        if pick_shape is None or pick_shape == source_shape or pick_gdf is None:
            return found, ""
        point = found[1].representative_point()
        picked = pick_cell_at_point(pick_gdf, float(point.x), float(point.y))
        if picked is None:
            return None, f"No {pick_shape} cell lies at {source_shape} cell {cell_id}."
        return picked, ""

    def _on_umap_point_clicked(self, panel_key: str, row: int):
        """Select the clicked UMAP cell in its own store's spatial view."""
        state = self._umap_state()
        view = self._umap_view_for_panel(state, panel_key) if state is not None else None
        embedding = view.embeddings.get(state.source) if view is not None else None
        if embedding is None or not (0 <= int(row) < len(embedding)):
            return
        cell_id = int(embedding.cell_ids[int(row)])
        gated = (
            self._paired_pick_segmentation(view.dataset) is None
            if state.paired
            else not self._cell_inspector_pickable()
        )
        if gated:
            self._set_status(
                "Cell selection is paused while the cell-inspector segmentation "
                "layer is hidden; show it to pick cells from the UMAP."
            )
            return
        picked, reason = self._umap_cell_to_inspector_cell(state, view, cell_id)
        if picked is None:
            self._set_status(f"{view.dataset}: could not select UMAP cell {cell_id}. {reason}")
            return
        target_id, geometry = picked
        view.row_cache[(state.source, str(target_id))] = int(row)
        if state.paired:
            self._add_paired_cell_selection(view.dataset, target_id, geometry)
        else:
            self._add_cell_selection(view.dataset, target_id, geometry)
        self._refresh_umap_highlights()
        widget = self._umap_widget
        if widget is None or widget.centre_on_pick:
            self._centre_view_on_geometry(geometry)

    def _add_paired_cell_selection(self, platform: str, cell_id, geometry):
        """Select one store's cell (a UMAP pick is specific to its modality)."""
        normalized = normalize_cell_key(cell_id)
        selections = self._paired_selected_cells.setdefault(platform, [])
        if not any(normalize_cell_key(existing) == normalized for existing, _g in selections):
            selections.append((cell_id, geometry))
        self._replace_paired_selection_layer(platform)
        self._remove_paired_anchor()
        self._update_paired_cell_info_overlay()
        self._set_status(f"Selected {platform} cell {cell_id} from its UMAP.")

    def _centre_view_on_geometry(self, geometry):
        """Pan (without zooming) so a selected cell is in the middle of the view."""
        try:
            centroid = geometry.centroid
            camera = self.viewer.camera
            center = list(camera.center)
            center[-2:] = [float(centroid.y), float(centroid.x)]
            camera.center = tuple(center)
        except Exception as exc:
            log.debug("Could not centre the view on the selected cell: %s", exc)

    # -- UMAP region of interest (lasso) ------------------------------------
    def set_umap_lasso_active(self, active: bool, *, tidy: bool = True):
        """Arm (or cancel) drawing one region in the spatial view or a UMAP.

        Arming does the one-off work up front -- mask centroids and, for a pair,
        registering the mirrored outline layers (a grid re-layout) -- so the
        drag itself stays smooth. Cancelling (``tidy``) restores the current
        region's outline, or removes the unused layers.
        """
        state = self._umap_state()
        active = bool(active) and state is not None
        if active and self._cell_group_picking:
            self.set_cell_group_picking(False)
        self._umap_lasso_armed = active
        if self._umap_widget is not None:
            self._umap_widget.set_lasso_active(active)
        if active and (self._umap_window is None or not self._umap_window.isVisible()):
            # The region's pie chart lives in the UMAP window.
            self.set_umap_window_visible(True)
        if self._umap_window is not None:
            self._umap_window.set_lasso_mode(active)
        if active:
            for view in state.views.values():
                self._source_centroids(state, view, state.source)
            if state.paired:
                self._ensure_paired_roi_outline_layers()
        elif tidy and state is not None:
            self._update_roi_spatial_outline(state)
        self._set_spatial_pan_enabled(not active)
        if active:
            self._set_status(
                "Draw a region of interest: hold the mouse button and drag around "
                "cells in the spatial view or a UMAP, then release."
            )

    def _ensure_paired_roi_outline_layers(self):
        """Register (empty) mirrored outline layers in both panes, in one layout pass."""
        registry = self._paired_registry
        if registry is None:
            return
        identities = [
            LayerIdentity(platform, ROI_PAIRED_ROLE, ROI_PAIRED_ELEMENT, "outline")
            for platform in ("MERSCOPE", "XENIUM")
        ]
        missing = [identity for identity in identities if registry.layer_for(identity) is None]
        if not missing:
            return
        previous = self._active_layer()
        width = ROI_OUTLINE_CANVAS_PX * (self._um_per_canvas_px() or 1.0)
        with registry.deferred_order():
            for identity in missing:
                registry.register_layer(
                    identity,
                    napari.layers.Shapes(
                        [],
                        shape_type="path",
                        name="region outline",
                        edge_color=UMAP_ROI_COLOR,
                        face_color="transparent",
                        edge_width=width,
                        opacity=1.0,
                    ),
                )
            self._remove_paired_anchor()
        self._restore_active_layer(previous)

    def _set_spatial_pan_enabled(self, enabled: bool):
        """Stop napari panning while a drag draws a lasso (and restore it after)."""
        camera = getattr(self.viewer, "camera", None)
        if camera is None:
            return
        if enabled:
            # Hand control back to napari's own rule (the active layer's mode);
            # when that cannot be read, panning must still come back.
            active = self._active_layer()
            enabled = bool(getattr(active, "mouse_pan", True)) if active is not None else True
        try:
            camera.mouse_pan = bool(enabled)
        except Exception as exc:
            log.debug("Could not toggle napari panning: %s", exc)

    def _lasso_dataset_xy(self, event):
        xy = self._event_world_xy(event)
        adapter = getattr(self, "_left_panel_adapter", None)
        return adapter.unrotate_world_xy(xy) if xy is not None and adapter is not None else xy

    def _spatial_lasso_gesture(self, event):
        """Generator driving one press-drag-release lasso in the spatial view.

        World coordinates are shared by both panes of a pair (the aligned
        MERSCOPE data is drawn in the Xenium frame), so the same outline is
        drawn in, and selects cells from, both stores.
        """
        if getattr(event, "button", 1) not in (1, None):
            return
        start = self._lasso_dataset_xy(event)
        if start is None:
            return
        # napari re-derives camera panning from the active layer, so re-assert
        # it for every gesture.
        self._set_spatial_pan_enabled(False)
        points = [start]
        last_px = self._event_canvas_position(event)
        last_draw = 0.0
        yield
        while str(getattr(event, "type", "")) == "mouse_move":
            xy = self._lasso_dataset_xy(event)
            px = self._event_canvas_position(event)
            moved = (
                last_px is None
                or px is None
                or float(np.linalg.norm(px - last_px)) >= UMAP_LASSO_MIN_STEP_PX
            )
            if xy is not None and moved:
                points.append(xy)
                last_px = px
                now = time.monotonic()
                if now - last_draw >= 0.03 and len(points) >= 2:
                    self._draw_roi_outline(np.asarray(points), closed=False)
                    last_draw = now
            yield
        end = self._lasso_dataset_xy(event)
        if end is not None:
            points.append(end)
        self._finish_lasso("spatial", np.asarray(points, dtype=float))

    def _on_umap_lasso_completed(self, panel_key: str, polygon):
        self._finish_lasso("umap", np.asarray(polygon, dtype=float), panel_key=panel_key)

    def _finish_lasso(self, space: str, polygon: np.ndarray, panel_key: str | None = None):
        """Close a drawn outline into the region of interest and show it.

        A spatial outline selects cells in every store; a UMAP outline is
        specific to the store whose embedding it was drawn on (UMAPs of
        different modalities are not harmonised), so it clears the others.
        """
        state = self._umap_state()
        if state is None:
            return
        polygon = np.asarray(polygon, dtype=float).reshape(-1, 2)
        if polygon.shape[0] < 3 or float(np.ptp(polygon, axis=0).min()) <= 0:
            self._update_roi_spatial_outline(state)  # drop any half-drawn path
            self._set_status(
                "That region was too small: hold the mouse button and drag around "
                "the cells to outline them."
            )
            return
        # One region per press of "Draw region of interest", so napari panning
        # and UMAP dragging come straight back once the outline is closed.
        self.set_umap_lasso_active(False, tidy=False)
        if space == "umap":
            target = self._umap_view_for_panel(state, panel_key or "")
            targets = [target] if target is not None else []
        else:
            targets = list(state.views.values())
        for view in state.views.values():
            chosen = any(view is target for target in targets)
            view.roi = (
                UmapRoi(space=str(space), polygon=polygon, source=state.source)
                if chosen
                else None
            )
            self._assign_roi_cells(state, view)
        if self._umap_widget is not None:
            self._umap_widget.set_roi_available(True)
        with self._paired_layer_batch():
            self._update_roi_spatial_outline(state)
            for view in state.views.values():
                self._update_roi_cells_layer(state, view)
        if self._umap_window is None or not self._umap_window.isVisible():
            self.set_umap_window_visible(True)
        else:
            self._refresh_umap()
        counts = [
            f"{view.dataset + ' ' if state.paired else ''}{view.roi.rows.size:,}"
            for view in state.views.values()
            if view.roi is not None and view.roi.rows is not None
        ]
        if counts:
            self._set_status(
                f"Region of interest holds {' and '.join(counts)} "
                f"{cell_type_source_label(state.source)} cells."
            )

    def clear_umap_roi(self):
        """Remove the region of interest from every view."""
        state = self._umap_state_obj
        if state is not None:
            for view in state.views.values():
                view.roi = None
        self._reset_umap_roi_views()
        self._refresh_umap()

    def _reset_umap_roi_views(self):
        """Drop the region's spatial layers and disarm drawing (not the state)."""
        was_armed = self._umap_lasso_armed
        self._umap_lasso_armed = False
        if was_armed:
            self._set_spatial_pan_enabled(True)
        if self._umap_window is not None:
            self._umap_window.set_lasso_mode(False)
            for panel in self._umap_window.panels().values():
                panel.canvas.set_roi_polygon(None)
                panel.set_roi_summary(None)
        token = self._task_cancel_events.get("umap-roi")
        if token is not None:
            token.set()
            self._finish_task_token("umap-roi", token)
        self._roi_layer_generation += 1
        self._roi_cells_layer_key = None
        self._remove_roi_layers(outline=True, cells=True)
        if self._umap_widget is not None:
            self._umap_widget.set_lasso_active(False)
            self._umap_widget.set_roi_available(False)

    def _paired_layer_batch(self):
        """Group paired registrations so the grid is re-laid out once."""
        registry = self._paired_registry
        return registry.deferred_order() if registry is not None else nullcontext()

    @staticmethod
    def _roi_slot(part: str) -> LayerSlotKey:
        return LayerSlotKey(ROI_PAIRED_ROLE, ROI_PAIRED_ELEMENT, part)

    def _remove_roi_layers(self, *, outline: bool, cells: bool):
        """Remove region layers (standalone names, or a pair's annotation slots)."""
        if self._paired_registry is not None:
            with self._paired_layer_batch():
                for part, wanted in (("outline", outline), ("cells", cells)):
                    if wanted:
                        self._remove_paired_slot(self._roi_slot(part))
        if outline:
            self._remove_layer_by_name(ROI_OUTLINE_LAYER)
        if cells:
            self._remove_layer_by_name(ROI_CELLS_LAYER)

    def _roi_outline_layers(self) -> list:
        registry = self._paired_registry
        if registry is not None:
            layers = [
                registry.layer_for(LayerIdentity(platform, ROI_PAIRED_ROLE, ROI_PAIRED_ELEMENT, "outline"))
                for platform in ("MERSCOPE", "XENIUM")
            ]
            return [layer for layer in layers if layer is not None]
        layer = self._get_layer_by_name(ROI_OUTLINE_LAYER)
        return [layer] if layer is not None else []

    def _source_centroids(self, state: CellUmapState, view: UmapView, source: str):
        """Cached ``(ids, x, y)`` mask centroids for a cell-type source's masks."""
        shape_key, gdf = self._umap_source_shapes(state, view, source)
        cached = view.centroids.get(shape_key)
        if cached is not None:
            return cached
        empty = (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0))
        if gdf is None:
            return empty
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # geographic-CRS centroid warnings
            centroids = gdf.geometry.centroid
        ids, valid = cell_ids_as_int64(np.asarray(gdf.index))
        cached = (
            ids[valid],
            np.asarray(centroids.x, dtype=np.float64)[valid],
            np.asarray(centroids.y, dtype=np.float64)[valid],
        )
        view.centroids[shape_key] = cached
        return cached

    def _assign_roi_cells(self, state: CellUmapState, view: UmapView) -> bool:
        """Find the region's cells among the current source's embedding rows.

        A spatial outline takes the cells whose mask centroid lies inside it; a
        UMAP outline takes the embedding points inside it. Either way only cells
        with a UMAP row are kept, so the UMAP and spatial views show the same set.
        """
        roi = view.roi
        embedding = view.embeddings.get(state.source)
        if roi is None or embedding is None:
            return False
        if roi.space == "umap":
            rows = np.flatnonzero(points_in_polygon(embedding.coords, roi.polygon))
        else:
            ids, xs, ys = self._source_centroids(state, view, state.source)
            inside = points_in_polygon(np.column_stack([xs, ys]), roi.polygon)
            rows = embedding.rows_for_ids(ids[inside])
            rows = np.unique(rows[rows >= 0])
        roi.rows = rows.astype(np.int64, copy=False)
        roi.cell_ids = np.asarray(embedding.cell_ids)[roi.rows]
        roi.source = state.source
        return True

    def _sync_roi_to_source(self, state: CellUmapState, view: UmapView):
        """Keep a view's region consistent with the UMAP's (possibly new) source."""
        roi = view.roi
        if roi is None:
            return
        if roi.source != state.source and roi.space == "umap":
            # A UMAP outline only means something on the embedding it was drawn on.
            label = cell_type_source_label(roi.source)
            view.roi = None
            self._update_roi_cells_layer(state, view)
            if self._umap_widget is not None and not any(
                other.roi is not None for other in state.views.values()
            ):
                self._umap_widget.set_roi_available(False)
            self._umap_status_note = (
                f"Cleared the region of interest: it was drawn on the {label} UMAP."
            )
            return
        if roi.rows is None or roi.source != state.source:
            if self._assign_roi_cells(state, view):
                self._update_roi_cells_layer(state, view)

    def _draw_roi_outline(self, points_xy: np.ndarray, *, closed: bool):
        """Draw (or redraw) the lasso outline; a pair draws it in both panes."""
        points_xy = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        if points_xy.shape[0] < 2:
            return
        data = points_xy[:, ::-1]  # napari (y, x)
        width = ROI_OUTLINE_CANVAS_PX * (self._um_per_canvas_px() or 1.0)
        shape_type = "polygon" if closed and points_xy.shape[0] >= 3 else "path"
        registry = self._paired_registry
        try:
            if registry is not None:
                previous = self._active_layer()
                added = False
                with registry.deferred_order():
                    for platform in ("MERSCOPE", "XENIUM"):
                        identity = LayerIdentity(
                            platform, ROI_PAIRED_ROLE, ROI_PAIRED_ELEMENT, "outline"
                        )
                        layer = registry.layer_for(identity)
                        if layer is None:
                            registry.register_layer(
                                identity,
                                napari.layers.Shapes(
                                    [data],
                                    shape_type=shape_type,
                                    name="region outline",
                                    edge_color=UMAP_ROI_COLOR,
                                    face_color="transparent",
                                    edge_width=width,
                                    opacity=1.0,
                                ),
                            )
                            added = True
                        else:
                            layer.data = []
                            layer.add(
                                [data],
                                shape_type=shape_type,
                                edge_width=width,
                                edge_color=UMAP_ROI_COLOR,
                                face_color="transparent",
                            )
                    if added:
                        self._remove_paired_anchor()
                if added:
                    self._restore_active_layer(previous)
                return
            layer = self._get_layer_by_name(ROI_OUTLINE_LAYER)
            if layer is None:
                previous = self._active_layer()
                self.viewer.add_shapes(
                    [data],
                    shape_type=shape_type,
                    name=ROI_OUTLINE_LAYER,
                    edge_color=UMAP_ROI_COLOR,
                    face_color="transparent",
                    edge_width=width,
                    opacity=1.0,
                )
                self._restore_active_layer(previous)
            else:
                layer.data = []
                layer.add(
                    [data],
                    shape_type=shape_type,
                    edge_width=width,
                    edge_color=UMAP_ROI_COLOR,
                    face_color="transparent",
                )
        except Exception as exc:
            log.debug("Could not draw the region outline: %s", exc)

    def _update_roi_spatial_outline(self, state: CellUmapState | None):
        roi = None
        if state is not None:
            roi = next(
                (
                    view.roi
                    for view in state.views.values()
                    if view.roi is not None and view.roi.space == "spatial"
                ),
                None,
            )
        if roi is None:
            if self._umap_lasso_armed and self._paired_registry is not None:
                # Keep the prepared mirrored layers while drawing is armed.
                for layer in self._roi_outline_layers():
                    layer.data = []
                return
            self._remove_roi_layers(outline=True, cells=False)
            return
        self._draw_roi_outline(roi.polygon, closed=True)

    def _active_layer(self):
        try:
            return self.viewer.layers.selection.active
        except Exception:
            return None

    def _restore_active_layer(self, layer):
        """Undo napari selecting a helper layer we just added."""
        if layer is None or layer not in list(self.viewer.layers):
            return
        try:
            self.viewer.layers.selection.active = layer
        except Exception:
            pass
        if self._umap_lasso_armed:
            self._set_spatial_pan_enabled(False)

    def _roi_color_dict(self, roi: UmapRoi) -> dict:
        color = tuple(float(c) for c in rgba_array(UMAP_ROI_COLOR, alpha=1.0))
        color_dict: dict = {0: (0.0, 0.0, 0.0, 0.0), None: (0.0, 0.0, 0.0, 0.0)}
        for cell_id in np.asarray(roi.cell_ids if roi.cell_ids is not None else []).tolist():
            color_dict[int(cell_id)] = color
        return color_dict

    def _update_roi_cells_layer(self, state: CellUmapState, view: UmapView):
        """Outline the region's cells in the spatial view (one Labels layer)."""
        if state.paired:
            self._update_paired_roi_cells_layer(state, view)
            return
        roi = view.roi
        if roi is None or roi.cell_ids is None or roi.cell_ids.size == 0:
            self._roi_layer_generation += 1
            self._roi_cells_layer_key = None
            self._remove_layer_by_name(ROI_CELLS_LAYER)
            return
        key = (view.dataset, self._mask_shape_key_for_source(roi.source))
        layer = self._get_layer_by_name(ROI_CELLS_LAYER)
        if layer is not None and self._roi_cells_layer_key == key:
            # Same masks: a new region only needs a new colormap.
            self._roi_layer_generation += 1
            self._recolor_roi_cells_layer(layer, roi)
            return
        # Different masks (or none yet): never leave the previous region's
        # outlines showing while the new raster is prepared.
        self._roi_cells_layer_key = None
        self._remove_layer_by_name(ROI_CELLS_LAYER)
        self._start_roi_cells_layer_build(state, roi.source, key)

    def _update_paired_roi_cells_layer(self, state: CellUmapState, view: UmapView):
        """Register (or recolour) one platform's region-cell outlines in the grid.

        The materialized paired labels are read lazily and never built, so this
        runs on the GUI thread like the paired cell-type fill.
        """
        registry = self._paired_registry
        session = self._paired_session
        if registry is None or session is None:
            return
        identity = LayerIdentity(view.dataset, ROI_PAIRED_ROLE, ROI_PAIRED_ELEMENT, "cells")
        roi = view.roi
        if roi is None or roi.cell_ids is None or roi.cell_ids.size == 0:
            if registry.layer_for(identity) is not None:
                registry.unload_layer(identity)
            if not any(
                registry.layer_for(identity.for_platform(platform)) is not None
                for platform in ("MERSCOPE", "XENIUM")
            ):
                self._remove_paired_slot(self._roi_slot("cells"))
            return
        segmentation = self._paired_segmentation_for_cell_type(view.dataset, roi.source)
        if segmentation is None:
            self._set_status(f"{view.dataset}: no aligned masks for {roi.source}.")
            return
        layer = registry.layer_for(identity)
        if layer is not None and (layer.metadata or {}).get(
            "spatialdata_label_key"
        ) == segmentation.label_key:
            self._recolor_roi_cells_layer(layer, roi)
            return
        levels, label_key = self._paired_label_levels(view.dataset, segmentation, outline=False)
        if not levels:
            self._set_status(f"{view.dataset}: the region's masks have no label raster.")
            return
        layer = napari.layers.Labels(
            levels if len(levels) > 1 else levels[0],
            name="region cells",
            affine=self._paired_napari_affine(session.contract),
            cache=NAPARI_DASK_CACHE_ENABLED,
            colormap=DirectLabelColormap(color_dict=self._roi_color_dict(roi)),
            multiscale=len(levels) > 1,
            opacity=1.0,
            blending="translucent",
            visible=True,
            metadata={"spatialdata_label_key": label_key},
        )
        try:
            layer.contour = ROI_CELL_CONTOUR_PX
        except Exception as exc:
            log.debug("Could not draw region cells as outlines: %s", exc)
        previous = self._active_layer()
        registry.register_layer(identity, layer)
        self._remove_paired_anchor()
        self._restore_active_layer(previous)
        self._recolor_roi_cells_layer(layer, roi)

        def recolor_if_current():
            current = view.roi
            if current is not None and registry.layer_for(identity) is layer:
                self._recolor_roi_cells_layer(layer, current)

        self._reapply_labels_colormap_after_first_slice(layer, recolor_if_current)

    def _recolor_roi_cells_layer(self, layer, roi: UmapRoi):
        try:
            layer.colormap = DirectLabelColormap(color_dict=self._roi_color_dict(roi))
            layer.refresh()
        except Exception as exc:
            log.debug("Could not recolour the region cells layer: %s", exc)
        self._force_canvas_redraw()

    def _start_roi_cells_layer_build(self, state: CellUmapState, source: str, key: tuple):
        cancel_token = self._begin_task_token("umap-roi", key)
        if cancel_token is None:
            return  # already building this mask; it recolours on arrival
        self._roi_layer_generation += 1
        generation = self._roi_layer_generation
        self._set_status(f"{state.dataset}: outlining the region's cells…")

        def compute():
            with self._store_io_slots:
                self._raise_if_task_cancelled(cancel_token.is_set, state.dataset)
                label_key = self._ensure_label_key_for_segmentation(
                    source,
                    cancel_check=cancel_token.is_set,
                    expected_dataset=state.dataset,
                )
                label_levels, napari_affine = self._build_cellpose_label_display(
                    label_key,
                    cancel_check=cancel_token.is_set,
                    expected_dataset=state.dataset,
                )
            return {
                "label_key": label_key,
                "label_levels": label_levels,
                "napari_affine": napari_affine,
            }

        def apply(payload):
            self._apply_roi_cells_layer(generation, state, key, payload, cancel_token)

        def handle_error(exc):
            self._finish_task_token("umap-roi", cancel_token)
            if generation != self._roi_layer_generation or cancel_token.is_set():
                return
            message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
            self._set_status(f"{state.dataset}: could not outline the region's cells: {message}")
            log.error("[%s] Region-of-interest outline failed: %s", state.dataset, message)

        if thread_worker is None:
            try:
                payload = compute()
            except Exception as exc:
                handle_error(exc)
                return
            apply(payload)
            return
        worker = thread_worker(compute)()
        worker.returned.connect(apply)
        worker.errored.connect(handle_error)
        self._umap_workers[("umap-roi",) + tuple(key)] = worker
        worker.start()

    def _apply_roi_cells_layer(
        self,
        generation: int,
        state: CellUmapState,
        key: tuple,
        payload: dict,
        token: Event,
    ):
        self._finish_task_token("umap-roi", token)
        self._umap_workers.pop(("umap-roi",) + tuple(key), None)
        roi = state.primary.roi
        if (
            token.is_set()
            or self._umap_state_obj is not state
            or roi is None
            or roi.cell_ids is None
            or roi.cell_ids.size == 0
            or (state.dataset, self._mask_shape_key_for_source(roi.source)) != key
        ):
            return
        label_levels = payload["label_levels"]
        if not label_levels:
            self._set_status(f"{state.dataset}: the region's masks have no 2D levels.")
            return
        self._remove_layer_by_name(ROI_CELLS_LAYER)
        previous = self._active_layer()
        layer = self.viewer.add_labels(
            label_levels if len(label_levels) > 1 else label_levels[0],
            name=ROI_CELLS_LAYER,
            affine=payload["napari_affine"],
            cache=NAPARI_DASK_CACHE_ENABLED,
            colormap=DirectLabelColormap(color_dict=self._roi_color_dict(roi)),
            multiscale=len(label_levels) > 1,
            opacity=1.0,
            blending="translucent",
            visible=True,
        )
        try:
            layer.contour = ROI_CELL_CONTOUR_PX
        except Exception as exc:
            log.debug("Could not draw region cells as outlines: %s", exc)
        self._restore_active_layer(previous)
        self._roi_cells_layer_key = key
        self._recolor_roi_cells_layer(layer, roi)

        def recolor_if_current():
            current = state.primary.roi if self._umap_state_obj is state else None
            if current is not None and self._get_layer_by_name(ROI_CELLS_LAYER) is layer:
                self._recolor_roi_cells_layer(layer, current)

        self._reapply_labels_colormap_after_first_slice(layer, recolor_if_current)
        self._schedule_canvas_visibility_repair(state.dataset)
        self._set_status(
            f"{state.dataset}: outlined {roi.cell_ids.size:,} cells in the region of interest."
        )

    def _umap_roi_summary(
        self,
        state: CellUmapState,
        view: UmapView,
        embedding: CellUmapEmbedding,
        colouring,
    ):
        """Cell-type make-up of a view's region for its panel's pie chart."""
        roi = view.roi
        if roi is None or roi.rows is None:
            return None
        kind = state.colour_by if state.colour_by in CELL_TYPE_LEVEL_LABELS else "broad"
        labels = self._umap_labels(state, view, embedding, kind)
        scheme = self._umap_scheme(state, view, kind)
        note = ""
        values = getattr(colouring, "values", None)
        if values is not None and roi.rows.size:
            region_values = np.asarray(values)[roi.rows]
            finite = region_values[np.isfinite(region_values)]
            all_finite = np.asarray(values)[np.isfinite(values)]
            if finite.size and all_finite.size:
                note = (
                    f"Mean {colouring.title}: {float(finite.mean()):.4g} in the region "
                    f"vs {float(all_finite.mean()):.4g} overall."
                )
        return summarise_roi_labels(
            labels[roi.rows],
            scheme.colors if scheme is not None else {},
            level=CELL_TYPE_LEVEL_LABELS.get(kind, "Cell type"),
            drawn_in=(
                "the spatial view"
                if roi.space == "spatial"
                else (f"the {view.dataset} UMAP" if state.paired else "the UMAP")
            ),
            note=note,
        )

    def close_gene_inspector(self, dataset_name: str):
        if self._paired_session is not None:
            had = any(
                platform in self._gene_inspector_states
                for platform in ("MERSCOPE", "XENIUM")
            )
            self._teardown_paired_gene_inspector(clear_widget=True)
            self._end_progress("transcripts")
            if had:
                self._set_status(
                    "Paired transcripts unloaded from both datasets."
                )
            return
        ds = str(dataset_name).upper()
        had = ds in self._gene_inspector_states
        self._teardown_gene_inspector(ds)
        self._end_progress("transcripts")
        if had:
            self._set_status(f"{ds} unloaded transcripts. Use 'Load transcripts' to bring them back.")

    def _teardown_gene_inspector(self, ds: str):
        ds = str(ds).upper()
        # Cancel any in-flight build so a stale result cannot install layers.
        token = self._task_cancel_events.pop("transcripts", None)
        if token is not None:
            token.set()
        self._task_keys.pop("transcripts", None)
        self._gene_build_generation += 1
        self._gene_build_worker = None
        state = self._gene_inspector_states.pop(ds, None)
        if state is not None:
            self._cancel_gene_layer_chain(state)
            self._atera_teardown(state)
        if state is not None and state.rebuild_timer is not None:
            try:
                state.rebuild_timer.stop()
            except Exception:
                pass
        self._remove_layers_by_prefix(layer_name_prefix(ds, "genes"))
        self._invalidate_cell_inspection(ds)
        if self._gene_inspector_widget is not None and self._gene_inspector_widget.dataset == ds:
            self._gene_inspector_widget.clear()

    def _cancel_gene_layer_chain(self, state: GeneInspectorState) -> None:
        """Stop a chunked layer creation of ``state`` and hide its progress."""
        chain = getattr(state, "layer_chain", None)
        state.layer_chain = None
        if chain is not None and getattr(self, "_gene_layer_chain", None) is chain:
            self._gene_layer_chain = None
            self._end_progress(GENE_LAYERS_PROGRESS_KEY)

    def _clear_gene_inspector_states(self):
        self._gene_build_generation += 1
        self._gene_build_worker = None
        for state in list(self._gene_inspector_states.values()):
            self._cancel_gene_layer_chain(state)
            self._atera_teardown(state)
            if state.rebuild_timer is not None:
                try:
                    state.rebuild_timer.stop()
                except Exception:
                    pass
        self._gene_inspector_states.clear()
        self._invalidate_cell_inspection(None)
        if self._gene_inspector_widget is not None:
            self._gene_inspector_widget.clear()

    def load_selected_image(self, dataset_name: str, image_channels):
        if self._registration_active():
            self._set_status(REGISTRATION_IMAGES_STATUS)
            return None
        entries = [(str(k), str(c)) for k, c in image_channels]
        if not entries:
            self._set_status("No image channel selected.")
            return
        self.load_images_on_demand(dataset_name, image_channels=entries)

    def unload_selected_images(self, dataset_name: str, image_channels):
        if self._registration_active():
            self._set_status(REGISTRATION_IMAGES_STATUS)
            return None
        if self._paired_session is not None and self._paired_registry is not None:
            removed = 0
            for slot_key, _channel in [
                (str(key), str(channel)) for key, channel in image_channels
            ]:
                removed += len(
                    self._remove_paired_slot(
                        LayerSlotKey("image", channel=slot_key)
                    )
                )
                self._paired_session.loaded_image_slots.discard(slot_key)
            self._publish_loaded_image_entries()
            self._set_status(f"Paired view removed {removed} image layer(s).")
            return removed
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return
        ds = str(dataset_name).upper()
        removed = 0
        for image_key, channel in [(str(k), str(c)) for k, c in image_channels]:
            name = make_layer_name(ds, "image", image_key, channel)
            before = len(self.viewer.layers)
            self._remove_layer_by_name(name)
            if len(self.viewer.layers) < before:
                removed += 1
        self._publish_loaded_image_entries()
        self._set_status(f"{ds} removed {removed} image channel layer(s).")

    def load_images_on_demand(self, dataset_name: str, image_channels=None):
        if self._registration_active():
            self._set_status(REGISTRATION_IMAGES_STATUS)
            return None
        if self._paired_session is not None:
            slot_keys = (
                None
                if image_channels is None
                else [str(key) for key, _channel in image_channels]
            )
            added = self._load_paired_image_slots(slot_keys)
            self._set_status(
                f"Paired view loaded {added} materialized image layer(s)."
            )
            return added
        if not self._ensure_dataset_is_active(dataset_name):
            self._set_status(f"Could not activate dataset {dataset_name}.")
            return

        ds = str(dataset_name).upper()
        self._ensure_images_loaded(ds)
        if self._x_transform is None or self._y_transform is None:
            raise RuntimeError("Image transform is not initialized.")

        images_sdata = self._active_images_sdata
        only_channels = {(str(k), str(c)) for k, c in image_channels} if image_channels is not None else None
        only_keys = {k for k, _c in only_channels} if only_channels is not None else None
        request_key = (
            ds,
            tuple(sorted(only_channels)) if only_channels is not None else ("__all__",),
            int(getattr(self.args, "image_pyramid_downsample", 4)),
        )
        cancel_token = self._begin_task_token("images", request_key)
        if cancel_token is None:
            self._set_status(f"{ds}: that image load is already running.")
            return
        self._image_build_generation += 1
        generation = self._image_build_generation
        scope = "selected channels" if only_channels is not None else "all images"
        # Time-to-first-pixel: install a temporary lazy/synthetic view before the
        # one-time materialized cache build starts.  The apply phase swaps it for
        # the fast persisted pyramid without changing the user's layer choices.
        if only_channels is None:
            self._remove_layers_by_prefix(layer_name_prefix(ds, "image"))
        else:
            for image_key, channel in only_channels:
                self._remove_layer_by_name(make_layer_name(ds, "image", image_key, channel))
        preview_stats = self._add_image_layers(
            ds,
            images_sdata,
            self._x_transform,
            self._y_transform,
            only_channels=only_channels,
            build_cache=False,
        )
        self._publish_loaded_image_entries()
        self._begin_progress(
            "images",
            f"{ds}: displayed {preview_stats['layers']} image layer(s); optimizing pyramids in background…",
        )
        target_sdata = self._active_sdata

        def compute():
            # Heavy: streams full-resolution channels once to materialize small
            # coarse-level pyramids into the zarr. Runs on a worker thread so the
            # UI stays responsive; the layer creation happens on the GUI thread.
            t0 = time.time()
            with self._store_io_slots:
                self._raise_if_task_cancelled(cancel_token.is_set, ds)
                self._prime_image_pyramid_caches(
                    ds,
                    images_sdata,
                    only_keys=only_keys,
                    target_sdata=target_sdata,
                    cancel_check=cancel_token.is_set,
                )
            return {"build_seconds": time.time() - t0, "only_channels": only_channels}

        if thread_worker is None:
            try:
                payload = compute()
            except Exception as exc:
                self._handle_image_build_error(generation, ds, exc, cancel_token)
                return
            self._apply_image_build(generation, ds, payload, cancel_token)
            return

        worker_factory = thread_worker(compute)
        worker = worker_factory()
        worker.returned.connect(
            lambda payload, gen=generation, d=ds, token=cancel_token: self._apply_image_build(
                gen, d, payload, token
            )
        )
        worker.errored.connect(
            lambda exc, gen=generation, d=ds, token=cancel_token: self._handle_image_build_error(
                gen, d, exc, token
            )
        )
        self._image_build_worker = worker
        worker.start()

    def _apply_image_build(
        self, generation: int, ds: str, payload: dict[str, object], token: Event | None = None
    ):
        if token is not None:
            self._finish_task_token("images", token)
        if (
            generation != self._image_build_generation
            or self.active_dataset != ds
            or (token is not None and token.is_set())
        ):
            return
        self._image_build_worker = None
        self._end_progress("images")
        only_channels = payload.get("only_channels")
        if only_channels is None:
            self._remove_layers_by_prefix(layer_name_prefix(ds, "image"))
        else:
            for image_key, channel in only_channels:
                self._remove_layer_by_name(make_layer_name(ds, "image", image_key, channel))
        stats = self._add_image_layers(
            ds, self._active_images_sdata, self._x_transform, self._y_transform, only_channels=only_channels
        )
        self._publish_loaded_image_entries()
        self._set_status(
            f"{ds} loaded image layers={stats['layers']} (failed={stats['failed_keys']}); "
            f"pyramid build={float(payload.get('build_seconds', 0.0)):.1f}s."
        )
        if int(stats.get("layers", 0)):
            self._schedule_canvas_visibility_repair(ds)

    def _handle_image_build_error(
        self, generation: int, ds: str, exc, token: Event | None = None
    ):
        if token is not None:
            self._finish_task_token("images", token)
        if generation != self._image_build_generation:
            return
        self._image_build_worker = None
        self._end_progress("images")
        message = exc[1] if isinstance(exc, tuple) and len(exc) > 1 else exc
        self._set_status(f"{ds} image load failed: {message}")
        log.error("[%s] Image pyramid build/load failed: %s", ds, message)


def log_environment_diagnostics(viewer) -> None:
    """Log the rendering stack once at startup to aid performance triage.

    Records the machine architecture (to catch Rosetta), the Qt binding, the
    VisPy backend, and — deferred until the GL context is live — the OpenGL
    renderer/vendor strings. On Apple Silicon this confirms whether napari is
    running natively and which GL implementation Metal is backing.
    """
    import platform

    try:
        log.info(
            "Environment: machine=%s platform=%s python=%s",
            platform.machine(),
            platform.platform(),
            sys.version.split()[0],
        )
    except Exception:
        pass
    try:
        import qtpy

        log.info("Qt binding: %s (Qt %s)", qtpy.API_NAME, getattr(qtpy, "QT_VERSION", "unknown"))
    except Exception as exc:  # pragma: no cover - depends on runtime env
        log.debug("Could not read Qt binding info (%s)", exc)

    try:
        import vispy
        import vispy.app

        log.info("VisPy: %s backend=%s", vispy.__version__, vispy.app.use_app().backend_name)
    except Exception as exc:  # pragma: no cover - depends on runtime env
        log.debug("Could not read VisPy info (%s)", exc)

    def _log_opengl():
        try:
            from vispy.gloo import gl

            log.info(
                "OpenGL: renderer=%s vendor=%s version=%s",
                gl.glGetParameter(gl.GL_RENDERER),
                gl.glGetParameter(gl.GL_VENDOR),
                gl.glGetParameter(gl.GL_VERSION),
            )
        except Exception as exc:  # pragma: no cover - depends on GL context
            log.debug("Could not read OpenGL info (%s)", exc)

    # The GL context is not realized until the event loop paints; defer the
    # query so glGetParameter runs against a live context.
    try:
        QTimer.singleShot(0, _log_opengl)
    except Exception:  # pragma: no cover - depends on runtime env
        pass


def application_icon_path() -> Path:
    """Return the packaged application-icon path."""
    return Path(__file__).resolve().parent / "assets" / "app_icon.png"


def install_macos_dock_icon(path: Path) -> bool:
    """Set the native Cocoa application icon for an unbundled macOS process."""
    if sys.platform != "darwin":
        return True
    try:
        from AppKit import NSApplication, NSImage

        image = NSImage.alloc().initWithContentsOfFile_(str(path))
        if image is None:
            raise ValueError(f"Cocoa could not read {path}")
        NSApplication.sharedApplication().setApplicationIconImage_(image)
        return True
    except Exception as exc:  # pragma: no cover - depends on the macOS runtime
        log.warning("Could not install the native macOS Dock icon (%s).", exc)
        return False


def install_application_icon(viewer) -> bool:
    """Install the packaged icon on the Qt application and napari window.

    Setting the native window icon is important on macOS because Qt uses it for
    the running application's Dock icon.  The QApplication-level icon covers
    other top-level/dialog windows and the task switcher on other platforms.
    """
    path = application_icon_path()
    icon = QIcon(str(path))
    if not path.is_file() or icon.isNull():
        log.warning("Application icon is missing or unreadable: %s", path)
        return False

    app = QApplication.instance()
    if app is None:  # napari.Viewer normally creates it before this is called.
        log.warning("Cannot install application icon before QApplication exists.")
        return False
    app.setWindowIcon(icon)

    qt_window = getattr(getattr(viewer, "window", None), "_qt_window", None)
    if qt_window is None:
        log.warning("Could not find napari's native Qt window to install its icon.")
        return False
    qt_window.setWindowIcon(icon)
    window_handle = qt_window.windowHandle()
    if window_handle is not None:
        window_handle.setIcon(icon)
    if not install_macos_dock_icon(path):
        return False
    log.info("Installed application icon from %s", path)
    return True


def request_gl_core_profile() -> None:
    """Request an OpenGL 4.1 core-profile context before the Qt app is created.

    On macOS the default (compatibility) context is capped at legacy OpenGL 2.1
    layered over Metal. A core profile is the only way to obtain GL 4.1 on Apple
    Silicon. This is experimental: some VisPy visuals assume legacy GL, so it is
    opt-in via --gl-core-profile. Must run before the first QOpenGLContext, i.e.
    before napari.Viewer() creates the QApplication.
    """
    try:
        from qtpy.QtGui import QSurfaceFormat

        fmt = QSurfaceFormat()
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setVersion(4, 1)
        QSurfaceFormat.setDefaultFormat(fmt)
        log.info("Requested OpenGL 4.1 core profile (experimental --gl-core-profile).")
    except Exception as exc:  # pragma: no cover - depends on runtime env
        log.warning("Could not request an OpenGL core profile (%s)", exc)


def startup_dataset_configs(args) -> dict[str, DatasetConfig]:
    """``{platform: DatasetConfig}`` for the ``--<platform>-zarr`` flags, in registry order."""
    datasets: dict[str, DatasetConfig] = {}
    for platform in supported_platforms():
        zarr_path = getattr(args, f"{platform.lower()}_zarr", None)
        if zarr_path is not None:
            datasets[platform] = dataset_config_for(platform, Path(zarr_path), args)
    return datasets


def apply_startup_store_detection(
    datasets: dict[str, DatasetConfig],
    args,
    *,
    paired: bool,
) -> tuple[dict[str, DatasetConfig], str | None]:
    """Check each CLI store against its authoritative platform metadata.

    Returns the (possibly re-labelled) configs and the initial dataset name.
    A standalone startup store whose ``merxen_schema.platform`` /
    ``merxen_native_latest.json`` names another platform is re-labelled to it
    (with a warning), unless that platform is already supplied. A paired
    startup only warns: :meth:`ComparisonViewerController.load_paired_dataset`
    refuses an authoritatively mismatched slot. Heuristic evidence never
    changes anything.
    """
    initial = getattr(args, "initial_dataset", None)
    out: dict[str, DatasetConfig] = {}
    for name, cfg in datasets.items():
        try:
            detection = detect_store_platform(cfg.zarr_path)
        except Exception as exc:
            log.warning("Could not detect the platform of %s (%s)", cfg.zarr_path, exc)
            out[name] = cfg
            continue
        detected = detection.platform
        if not detection.authoritative or detected is None or detected == name:
            out[name] = cfg
            continue
        if paired or detected in datasets or detected in out:
            log.warning(
                "%s was given as the %s store but its metadata says %s (%s).",
                cfg.zarr_path,
                name,
                detected,
                "; ".join(detection.evidence),
            )
            out[name] = cfg
            continue
        log.warning(
            "%s was given as the %s store but its metadata says %s (%s); opening it as %s.",
            cfg.zarr_path,
            name,
            detected,
            "; ".join(detection.evidence),
            detected,
        )
        out[detected] = dataset_config_for(detected, cfg.zarr_path, args)
        if initial == name:
            initial = detected
    return out, initial


def version_text() -> str:
    """What ``--version`` prints: the program name and the installed version."""
    from . import __version__

    return f"napari-compare-xenium-merscope {__version__}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="napari-compare-xenium-merscope",
        description=(
            "Napari comparison viewer for MERSCOPE and Xenium SpatialData outputs "
            "(Atera stores open standalone)."
        ),
    )
    parser.add_argument("--version", action="version", version=version_text())
    parser.add_argument("--merscope-zarr", default=None, type=Path, help="Path to MERSCOPE .zarr output")
    parser.add_argument("--xenium-zarr", default=None, type=Path, help="Path to Xenium .zarr output")
    parser.add_argument(
        "--atera-zarr",
        default=None,
        type=Path,
        help="Path to an Atera .zarr output (standalone viewing only)",
    )

    parser.add_argument(
        "--merscope-transform-path",
        default=None,
        type=Path,
        help=(
            "Optional MERSCOPE micron_to_mosaic_pixel_transform.csv path. Default: the CSV in "
            "or beside the zarr, else the zarr's merscope_cell_boundaries transform."
        ),
    )
    parser.add_argument(
        "--xenium-spec-path",
        default=None,
        type=Path,
        help="Optional Xenium experiment.xenium path (for pixel_size)",
    )
    parser.add_argument(
        "--atera-spec-path",
        default=None,
        type=Path,
        help=(
            "Optional Atera experiment.spatial path (for pixel_size). Default: "
            "atera/experiment_override.spatial, then atera/experiment.spatial, in or beside the zarr."
        ),
    )

    parser.add_argument(
        "--initial-dataset",
        default=None,
        choices=list(supported_platforms()),
        help="Dataset loaded first when the viewer opens (default: the first one supplied)",
    )
    parser.add_argument(
        "--paired-view",
        default=None,
        choices=(ViewMode.SIDE_BY_SIDE.value, ViewMode.STACKED_OVERLAY.value),
        help=(
            "Opt into simultaneous paired startup and choose its layout when "
            "both --merscope-zarr and --xenium-zarr are supplied. Without "
            "this option, --initial-dataset retains the standalone behavior."
        ),
    )
    parser.add_argument(
        "--registration-store",
        default=None,
        type=Path,
        help=(
            "Open a MerXen manual-registration store (<id>_prepared.zarr or "
            "<run_id>_registered.zarr) in the Manual registration tab at startup."
        ),
    )

    parser.add_argument(
        "--segmentation-source",
        default="shapes",
        choices=["shapes", "labels"],
        help="Load segmentation layers from shapes (vector) or labels (raster masks).",
    )

    # Startup auto-load controls. By default the viewer loads all images, the
    # Cellpose + ProSeg cell segmentations, and all transcripts (per-gene points).
    # Each --skip-* flag suppresses only the *startup* load of that layer type for
    # low-RAM systems; the layer can still be loaded manually from its tab.
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Do not auto-load image layers at startup (load them manually from the Images tab).",
    )
    parser.add_argument(
        "--skip-cellpose",
        action="store_true",
        help="Do not auto-load the Cellpose segmentation at startup (load it manually from the Cell segmentation tab).",
    )
    parser.add_argument(
        "--skip-proseg",
        action="store_true",
        help="Do not auto-load the ProSeg segmentation at startup (load it manually from the Cell segmentation tab).",
    )
    parser.add_argument(
        "--skip-proseg-hybrid",
        action="store_true",
        help="Do not auto-load the ProSeg hybrid segmentation at startup.",
    )
    parser.add_argument(
        "--skip-transcripts",
        action="store_true",
        help="Do not auto-load transcripts at startup (load them manually from the Gene inspector tab).",
    )
    parser.add_argument(
        "--label-chunk-size",
        default=2048,
        type=int,
        help="Chunk size in pixels for generated cached label masks.",
    )
    parser.add_argument(
        "--label-contour-width",
        default=1,
        type=int,
        help="Outline width in pixels for generated label outline display.",
    )
    parser.add_argument(
        "--label-interpolation",
        default="nearest",
        choices=("linear", "nearest"),
        help=(
            "Fixed screen interpolation for label-outline layers. The default "
            "'nearest' stays crisp and stable at every zoom; 'linear' remains "
            "available as an opt-in compatibility choice."
        ),
    )
    parser.add_argument(
        "--overwrite-labels",
        action="store_true",
        help="Rebuild cached label elements even if labels with the same keys already exist.",
    )
    parser.add_argument(
        "--overwrite-derived-caches",
        action="store_true",
        help="Rebuild viewer-derived density/outline/image-pyramid caches even when matching cache metadata exists.",
    )
    parser.add_argument(
        "--image-pyramid-downsample",
        default=4,
        type=int,
        help=(
            "Downsample factor between materialized image-pyramid levels for single-scale "
            "images (>=2). 4 keeps caches small; 2 is smoothest but ~5x larger."
        ),
    )
    parser.add_argument(
        "--visible-channels",
        default=None,
        help=(
            "Comma-separated channel names to show by default when images load (e.g. 'DAPI,PolyT'). "
            "Others are loaded but hidden and can be toggled in napari. Default: a DAPI-like channel, "
            "else the first channel."
        ),
    )
    parser.add_argument(
        "--session-cache-gb",
        default=None,
        type=float,
        help=(
            "RAM budget for prepared inactive dataset sessions. Default: 20%% of "
            "physical RAM, capped at 8 GB. Set 0 to disable cross-dataset reuse."
        ),
    )
    parser.add_argument(
        "--background-io-workers",
        default=2,
        type=int,
        help=(
            "Maximum simultaneous zarr-heavy image, mask, and transcript builds. "
            "Keeping this small avoids storage contention while Qt remains responsive."
        ),
    )
    parser.add_argument("--random-state", default=42, type=int, help="Random seed used for sampling")

    parser.add_argument(
        "--gene-spot-size",
        default=DEFAULT_GENE_SPOT_SIZE,
        type=float,
        help="Initial world-micron spot size for the per-gene transcript renderer",
    )
    parser.add_argument(
        "--gene-max-render-points",
        default=None,
        type=int,
        help=(
            "Cap on total per-gene points rendered at once; above this the store is uniformly "
            f"subsampled (0 = no cap). MERSCOPE/Xenium default: {DEFAULT_GENE_MAX_RENDER_POINTS:,}. "
            "Atera: the whole-slide sample budget; unset = AUTO (half the RAM over the measured "
            "bytes per point), 0 = every transcript, always clamped by the memory guard"
        ),
    )
    parser.add_argument(
        "--atera-transcript-mode",
        default=DEFAULT_ATERA_TRANSCRIPT_MODE,
        choices=ATERA_TRANSCRIPT_MODES,
        help=(
            "Atera transcripts: 'full' streams every file into a nested whole-slide sample of "
            "--gene-max-render-points points (default); 'lazy' shows a density overview and "
            "loads only the ticked genes"
        ),
    )
    parser.add_argument(
        "--atera-viewport-max-points",
        default=DEFAULT_ATERA_VIEWPORT_MAX_POINTS,
        type=int,
        help="Atera: cap on the transcripts streamed for the visible field at full density",
    )
    parser.add_argument(
        "--atera-overview-max-points",
        default=DEFAULT_ATERA_OVERVIEW_MAX_POINTS,
        type=int,
        help=(
            "Atera full mode: most points the All-transcript overview draws, a nested "
            "sub-sample of the loaded sample so the all-genes view stays smooth; ticked genes "
            "keep the whole sample (0 = draw every loaded point)"
        ),
    )
    parser.add_argument(
        "--gene-hide-assigned",
        action="store_true",
        help="Start the transcript view with assigned spots hidden",
    )
    parser.add_argument(
        "--gene-hide-background",
        action="store_true",
        help="Start the transcript view with background (unassigned) spots hidden",
    )
    parser.add_argument(
        "--gene-show-controls",
        action="store_true",
        help="Start the transcript view with control/blank probes shown",
    )
    parser.add_argument(
        "--gene-min-canvas-px",
        default=0.0,
        type=float,
        help=(
            "Minimum on-screen size (canvas pixels) for transcript spots. napari's "
            "default of 2 keeps zoomed-out spots at 2px so millions of them blanket "
            "the view into a solid mass; 0 lets spots shrink with zoom so density "
            "structure shows through."
        ),
    )
    parser.add_argument(
        "--gene-antialiasing",
        default=1.0,
        type=float,
        help=(
            "Antialiasing width (px) for transcript spots. >0 lets sub-pixel spots "
            "contribute partial opacity, so dense regions read darker than sparse "
            "ones (density structure appears when zoomed out). Set 0 for hard-edged "
            "spots if antialiasing costs too much performance."
        ),
    )
    parser.add_argument("--shape-edge-width", default=0.75, type=float, help="Segmentation/annotation edge width")
    parser.add_argument("--shape-opacity", default=0.95, type=float, help="Segmentation outline edge alpha")
    parser.add_argument("--image-opacity", default=1.0, type=float, help="Image layer opacity")

    parser.add_argument("--hide-images", action="store_true", help="Start with image layers hidden")
    parser.add_argument("--hide-shapes", action="store_true", help="Start with segmentation layers hidden")
    parser.add_argument(
        "--disable-async-slicing",
        action="store_true",
        help=(
            "Disable napari's background viewport slicing. The viewer enables it "
            "by default so lazy image and segmentation reads cannot block camera input."
        ),
    )
    parser.add_argument(
        "--gl-core-profile",
        action="store_true",
        help=(
            "Experimental: request an OpenGL 4.1 core-profile context instead of the macOS "
            "default legacy 2.1 context. Check the 'OpenGL: version=...' startup log to confirm. "
            "May affect rendering on some setups; leave off if visuals look wrong."
        ),
    )
    parser.add_argument("--package-smoke-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--package-smoke-test-no-opengl", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args()
    if args.registration_store is not None and (
        args.merscope_zarr is not None
        or args.xenium_zarr is not None
        or args.atera_zarr is not None
    ):
        parser.error(
            "--registration-store cannot be combined with --merscope-zarr, --xenium-zarr "
            "or --atera-zarr."
        )
    if args.atera_zarr is not None and (
        args.merscope_zarr is not None
        or args.xenium_zarr is not None
        or args.paired_view is not None
    ):
        parser.error(
            "--atera-zarr opens an Atera store standalone and cannot be combined with "
            "--merscope-zarr, --xenium-zarr or --paired-view (paired viewing supports "
            "MERSCOPE + Xenium only)."
        )
    if args.label_chunk_size <= 0:
        parser.error("--label-chunk-size must be positive.")
    if args.label_contour_width < 0:
        parser.error("--label-contour-width must be non-negative.")
    if args.image_pyramid_downsample < 2:
        parser.error("--image-pyramid-downsample must be >= 2.")
    if args.session_cache_gb is not None and args.session_cache_gb < 0:
        parser.error("--session-cache-gb must be non-negative.")
    if args.background_io_workers <= 0:
        parser.error("--background-io-workers must be positive.")
    return args


def check_frozen_atera_readers() -> None:
    """Prove the Atera transcript readers work in a frozen package.

    Atera transcripts are read with ``pyarrow.parquet`` directly (never through
    dask), so a bundle that dropped pyarrow's native libraries would only fail
    when an Atera store is opened. Round-trip a tiny dictionary-encoded parquet
    table in memory and import the engine and its viewer wiring.
    """
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import atera_transcripts, atera_viewer  # noqa: F401

    table = pa.table(
        {
            "x": pa.array([0.5, 1.5], type=pa.float32()),
            "feature_name": pa.array(["GFAP", "SNAP25"]).dictionary_encode(),
        }
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    buffer.seek(0)
    back = pq.ParquetFile(buffer).read()
    if back.column("feature_name").to_pylist() != ["GFAP", "SNAP25"]:
        raise RuntimeError("pyarrow.parquet did not round-trip the Atera smoke-test table.")
    if atera_transcripts.GENE_COLUMN != "feature_name":
        raise RuntimeError("The Atera transcript engine did not import correctly.")


def run_package_smoke_test_without_opengl() -> None:
    """Exercise the frozen Qt control panel on CI hosts without OpenGL."""
    check_frozen_atera_readers()
    app = QApplication.instance() or QApplication([])
    callback = lambda *args, **kwargs: None
    panel = ViewerControlPanel(
        datasets=[],
        gene_inspector_widget=None,
        cell_type_widget=None,
        load_callback=callback,
        load_selected_labels_callback=callback,
        unload_selected_shapes_callback=callback,
        load_transcripts_callback=callback,
        unload_transcripts_callback=callback,
        load_selected_image_callback=callback,
        load_all_images_callback=callback,
        unload_selected_image_callback=callback,
        load_cellpose_values_callback=callback,
        remove_cellpose_values_callback=callback,
        create_annotation_layers_callback=callback,
        set_annotation_piece_callback=callback,
        apply_annotation_piece_callback=callback,
        snap_annotation_side_edges_callback=callback,
        validate_annotation_callback=callback,
        export_annotation_callback=callback,
        create_object_annotation_callback=callback,
        validate_object_annotations_callback=callback,
        export_object_annotations_callback=callback,
        load_object_annotations_callback=callback,
        load_paired_callback=callback,
        load_standalone_callback=callback,
        switch_paired_view_callback=callback,
        load_registration_callback=callback,
        registration_widget=ManualRegistrationWidget(),
        initial_dataset=None,
    )
    if panel._tab_stack.currentIndex() != 6:
        raise RuntimeError("The empty viewer did not select the Dataset loader tab.")
    tab_titles = {button.text() for button in panel._tab_group.buttons()}
    if not {"Cell groups", "Manual registration", "HITL seg crops"} <= tab_titles:
        raise RuntimeError("The control panel is missing a Cell groups, Manual registration or HITL seg crops tab.")
    missing = [
        name for name in standalone_platforms() if name not in panel._load_standalone_buttons
    ]
    if missing or getattr(panel, "_load_standalone_atera_button", None) is None:
        raise RuntimeError(f"The Dataset loader is missing standalone buttons for {missing}.")
    panel.close()
    app.processEvents()


def main():
    args = parse_args()

    if args.package_smoke_test_no_opengl:
        run_package_smoke_test_without_opengl()
        return

    if args.merscope_zarr is not None and not args.merscope_zarr.exists():
        raise FileNotFoundError(f"MERSCOPE zarr path not found: {args.merscope_zarr}")
    if args.xenium_zarr is not None and not args.xenium_zarr.exists():
        raise FileNotFoundError(f"Xenium zarr path not found: {args.xenium_zarr}")
    atera_zarr = getattr(args, "atera_zarr", None)
    if atera_zarr is not None and not atera_zarr.exists():
        raise FileNotFoundError(f"Atera zarr path not found: {atera_zarr}")
    if args.registration_store is not None and not args.registration_store.exists():
        raise FileNotFoundError(
            f"Manual registration store not found: {args.registration_store}"
        )

    datasets = startup_dataset_configs(args)
    initial_pair = (
        "MERSCOPE" in datasets
        and "XENIUM" in datasets
        and args.paired_view is not None
    )
    datasets, initial_dataset = apply_startup_store_detection(
        datasets, args, paired=initial_pair
    )

    available_datasets = list(datasets.keys())
    if initial_pair:
        initial_dataset = None
    elif not datasets:
        initial_dataset = None
    elif initial_dataset not in datasets:
        initial_dataset = available_datasets[0]
        if args.initial_dataset is not None:
            log.info(
                "Initial dataset %s was not supplied; starting with %s.",
                args.initial_dataset,
                initial_dataset,
            )

    for cfg in datasets.values():
        validate_spatialdata_store_compatibility(cfg.zarr_path)

    if getattr(args, "gl_core_profile", False):
        request_gl_core_profile()

    dask_cache = install_thread_safe_napari_dask_cache()
    log.info(
        "Installed thread-safe napari Dask cache (budget %.1f GB)",
        float(dask_cache.cache.available_bytes) / (1024**3),
    )
    async_enabled = configure_napari_async_slicing(
        not bool(getattr(args, "disable_async_slicing", False))
    )
    log.info("napari asynchronous viewport slicing: %s", async_enabled)
    viewer = napari.Viewer(title="Spatialomics Viewer")
    install_application_icon(viewer)
    log_environment_diagnostics(viewer)
    controller = ComparisonViewerController(viewer=viewer, datasets=datasets, args=args)
    left_panel = NapariLeftPanelAdapter(viewer)

    # The gene inspector widget is embedded as the "Gene inspector" tab of the
    # control panel, so build it first and pass it in.
    gene_inspector = GeneInspectorWidget(
        close_callback=controller.close_gene_inspector,
        set_gene_visible_callback=controller.set_gene_visible,
        set_all_genes_callback=controller.set_all_genes_visible,
        set_spot_size_callback=controller.set_gene_spot_size,
        set_hide_background_callback=controller.set_gene_hide_background,
        set_show_controls_callback=controller.set_gene_show_controls,
        set_hide_assigned_callback=controller.set_gene_hide_assigned,
        set_colour_by_assignment_callback=controller.set_gene_colour_by_assignment,
        set_assignment_source_callback=controller.set_transcript_assignment_source,
        set_ordering_callback=controller.set_gene_ordering,
        set_genes_visible_callback=controller.set_genes_visible,
        set_overview_callback=controller.set_gene_overview,
        reload_atera_callback=controller.reload_atera_transcripts,
        set_atera_viewport_cap_callback=controller.set_atera_viewport_cap,
        spot_size=args.gene_spot_size,
        hide_assigned=args.gene_hide_assigned,
        hide_background=args.gene_hide_background,
        show_controls=args.gene_show_controls,
    )
    # The cell-type mask-fill widget is the "Cell type labels" tab.
    cell_type_widget = CellTypeWidget(
        close_callback=controller.close_cell_type_overlay,
        set_segmentation_callback=controller.set_cell_type_segmentation,
        set_kind_callback=controller.set_cell_type_kind,
        set_type_visible_callback=controller.set_cell_type_visible,
        set_types_visible_callback=controller.set_cell_types_visible,
        set_all_types_callback=controller.set_all_cell_types_visible,
        set_opacity_callback=controller.set_cell_type_opacity,
        set_bootstrap_callback=controller.set_cell_type_bootstrap,
        opacity=float(getattr(args, "shape_opacity", 0.95)),
    )
    # The "UMAP" tab: opens the floating UMAP window and picks its colouring.
    umap_widget = UmapControlWidget(
        set_window_visible_callback=controller.set_umap_window_visible,
        set_source_callback=controller.set_umap_source,
        set_colour_callback=controller.set_umap_colour,
        set_point_size_callback=controller.set_umap_point_size,
        set_lasso_active_callback=controller.set_umap_lasso_active,
        clear_roi_callback=controller.clear_umap_roi,
        set_bootstrap_callback=lambda value: controller.set_cell_type_bootstrap(controller.active_dataset, value),
    )
    # The "Manual registration" tab: landmark registration of two images.
    registration_widget = ManualRegistrationWidget()
    hitl_crop_widget = HitlCropWidget(viewer)
    # The "Cell groups" tab: click Cellpose masks into named, exportable groups.
    cell_group_widget = CellGroupWidget(
        set_picking_callback=controller.set_cell_group_picking,
        new_group_callback=controller.add_cell_group,
        rename_group_callback=controller.rename_cell_group,
        delete_group_callback=controller.delete_cell_group,
        clear_group_callback=controller.clear_cell_group,
        set_active_group_callback=controller.set_active_cell_group,
        export_callback=controller.export_cell_groups,
        load_callback=controller.load_cell_groups,
    )
    panel = ViewerControlPanel(
        datasets=available_datasets,
        gene_inspector_widget=gene_inspector,
        cell_type_widget=cell_type_widget,
        umap_widget=umap_widget,
        cell_group_widget=cell_group_widget,
        hitl_crop_widget=hitl_crop_widget,
        load_callback=controller.load_dataset,
        load_selected_labels_callback=controller.load_selected_labels,
        unload_selected_shapes_callback=controller.unload_selected_shapes,
        load_transcripts_callback=controller.open_gene_inspector,
        unload_transcripts_callback=controller.close_gene_inspector,
        load_selected_image_callback=controller.load_selected_image,
        load_all_images_callback=controller.load_images_on_demand,
        unload_selected_image_callback=controller.unload_selected_images,
        load_cellpose_values_callback=controller.load_cellpose_value_overlay,
        remove_cellpose_values_callback=controller.remove_cellpose_value_overlay,
        create_annotation_layers_callback=controller.create_cortical_depth_annotation_layers,
        load_annotations_callback=controller.load_cortical_depth_annotations,
        find_atlas_file_callback=controller.find_atlas_file,
        show_atlas_regions_callback=controller.show_atlas_regions,
        annotation_pieces_callback=controller.cortical_depth_pieces,
        set_annotation_piece_callback=controller.set_cortical_depth_current_piece,
        apply_annotation_piece_callback=controller.apply_cortical_depth_piece_to_selection,
        snap_annotation_side_edges_callback=controller.snap_cortical_depth_side_edges,
        validate_annotation_callback=controller.validate_cortical_depth_annotations,
        export_annotation_callback=controller.export_cortical_depth_annotations,
        create_object_annotation_callback=controller.create_distance_object_annotation_layer,
        validate_object_annotations_callback=controller.validate_distance_object_annotations,
        export_object_annotations_callback=controller.export_distance_object_annotations,
        load_object_annotations_callback=controller.load_distance_object_annotations,
        load_paired_callback=controller.load_paired_dataset,
        load_standalone_callback=controller.load_standalone_dataset,
        switch_paired_view_callback=controller.switch_paired_view,
        initial_dataset=initial_dataset,
        expand_layer_controls_callback=left_panel.expand_layer_controls,
        load_registration_callback=controller.load_registration_store,
        registration_widget=registration_widget,
        standalone_platform_callback=lambda: controller.last_standalone_platform,
    )
    controller.set_status_callback(panel.set_status)
    controller.set_progress_callback(panel.set_progress)
    controller.set_progress_value_callback(panel.set_progress_value)
    controller.set_shape_keys_callback(panel.set_shape_keys)
    controller.set_loaded_shape_keys_callback(panel.set_loaded_shape_keys)
    controller.set_image_entries_callback(panel.set_image_entries)
    controller.set_loaded_image_entries_callback(panel.set_loaded_image_entries)
    controller.set_datasets_changed_callback(panel.set_datasets)
    controller.set_paired_view_mode_callback(panel.set_paired_view_mode)
    controller.set_dataset_capabilities_callback(panel.set_dataset_capabilities)
    controller.set_paired_dataset_loaded_callback(panel.paired_dataset_loaded)
    controller.set_cellpose_value_options_callback(panel.set_cellpose_value_options)
    controller.set_registration_widget(registration_widget)
    controller.set_registration_dataset_loaded_callback(panel.registration_dataset_loaded)
    controller.set_registration_mode_callback(panel.set_registration_mode)
    controller.set_registration_tab_callback(panel.select_registration_tab)
    controller.set_gene_inspector_widget(gene_inspector)
    controller.set_cell_type_widget(cell_type_widget)
    controller.set_umap_widget(umap_widget)
    controller.set_cell_group_widget(cell_group_widget)
    controller.set_hitl_crop_widget(hitl_crop_widget)
    controller.set_spatialdata_explorer(panel.spatialdata_explorer)
    viewer_controls_dock = viewer.window.add_dock_widget(
        panel, area="right", name="Viewer Controls"
    )
    controller.set_viewer_controls_dock(viewer_controls_dock)

    simplify_napari_welcome_screen(viewer)
    welcome_overlay = DatasetWelcomeOverlay(
        viewer,
        panel._load_paired_button,
        start_visible=not bool(datasets) and args.registration_store is None,
    )
    panel.dataset_open_requested.connect(welcome_overlay.dismiss)
    # Keep the Qt helpers alive with the controller for the lifetime of the app.
    controller._left_panel_adapter = left_panel
    controller._dataset_welcome_overlay = welcome_overlay
    qt_window = getattr(viewer.window, "_qt_window", None)
    if qt_window is not None:
        registration_close_guard = RegistrationCloseGuard(controller, qt_window)
        qt_window.installEventFilter(registration_close_guard)
        controller._registration_close_guard = registration_close_guard  # keep alive

    controller.install_canvas_overlays()
    # Register the hidden inspector before the user enters full screen; clicks
    # then reveal/update an existing child dock rather than adding a new one.
    controller._ensure_cell_info_overlay()
    if initial_pair:
        controller.load_paired_dataset(
            datasets["MERSCOPE"].zarr_path,
            datasets["XENIUM"].zarr_path,
            args.paired_view,
        )
    elif initial_dataset is not None:
        loaded = controller.load_dataset(initial_dataset, force=True)
        if loaded:
            for dataset_name, config in datasets.items():
                panel.record_recent_dataset(dataset_name, config.zarr_path)
    elif args.registration_store is not None:
        controller.load_registration_store(args.registration_store)
    else:
        panel.set_status("No dataset loaded. Choose a dataset from the Dataset loader tab.")
    if args.package_smoke_test:
        # Installer CI exercises the fully frozen Qt/napari application, then
        # exits without requiring human interaction or loading a dataset.
        check_frozen_atera_readers()
        viewer.close()
        return
    napari.run()


if __name__ == "__main__":
    main()
