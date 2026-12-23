"""Tests for the Allen CCF borders and the automatic cortical-depth lines."""

from __future__ import annotations

import inspect
import json
import os
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from napari_compare_xenium_merscope import utils as U
from napari_compare_xenium_merscope import viewer as V


def _feature(role: str, kind: str, coordinates, **properties) -> dict:
    return {
        "type": "Feature",
        "properties": {"role": role, **properties},
        "geometry": {"type": kind, "coordinates": coordinates},
    }


def _write(path: Path, features: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


@pytest.fixture
def lines_file(tmp_path: Path) -> Path:
    piece = {"tissue_piece_id": "hemisphere_1"}
    ribbon = [[[0, 0], [1000, 0], [1000, 500], [0, 500], [0, 0]]]
    return _write(
        tmp_path / "store.zarr" / U.ATLAS_STORE_FOLDER / U.ATLAS_CORTICAL_LINES_NAME,
        [
            _feature("pial_boundary", "LineString", [[0, 0], [1000, 0]], **piece),
            _feature("gray_white_boundary", "LineString", [[0, 500], [1000, 500]], **piece),
            _feature("cortical_ribbon", "Polygon", ribbon, **piece),
            _feature("atlas_brain", "Polygon", [[[0, 0], [2000, 0], [2000, 2000], [0, 0]]]),
        ],
    )


@pytest.fixture
def regions_file(tmp_path: Path) -> Path:
    small = [[[0, 0], [100, 0], [100, 50], [0, 50], [0, 0]]]
    large = [[[0, 0], [900, 0], [900, 400], [0, 400], [0, 0]]]
    return _write(
        tmp_path / "ccf_regions_structure.geojson",
        [
            _feature("atlas_region", "Polygon", small, acronym="cc", name="corpus callosum", color="#CCCCCC"),
            _feature("atlas_region", "MultiPolygon", [large], acronym="VISp", name="Primary visual area", color="#08858C"),
        ],
    )


@pytest.fixture
def controller(tmp_path: Path):
    from napari.components import ViewerModel

    args = types.SimpleNamespace(label_interpolation="nearest", shape_edge_width=1.0)
    config = types.SimpleNamespace(zarr_path=tmp_path / "store.zarr")
    try:
        made = V.ComparisonViewerController(ViewerModel(), {"XENIUM": config}, args)
    except AttributeError:
        made = V.ComparisonViewerController.__new__(V.ComparisonViewerController)
        made.viewer, made.datasets, made.args = ViewerModel(), {"XENIUM": config}, args
        made._atlas_context_features = {}
        made._current_cortical_depth_piece_id = V.CORTICAL_DEPTH_DEFAULT_PIECE_ID
    made.active_dataset = "XENIUM"
    made._active_sdata = object()
    made._unsupported_tool_reason = lambda *_args: None
    made._set_status = lambda *_args: None
    return made


def test_atlas_regions_are_read_largest_first_in_display_order(regions_file: Path):
    regions = U.read_atlas_region_geojson(regions_file)

    assert regions.acronyms == ["VISp", "cc"]
    np.testing.assert_allclose(regions.rings[0].max(0), [400, 900])


def test_atlas_regions_reject_a_file_without_regions(lines_file: Path):
    with pytest.raises(ValueError, match="No atlas regions"):
        U.read_atlas_region_geojson(lines_file)


def test_atlas_file_is_found_in_the_store_then_in_the_results(tmp_path: Path, lines_file: Path):
    store = tmp_path / "store.zarr"
    assert U.find_atlas_file(store, U.ATLAS_CORTICAL_LINES_NAME) == lines_file

    latest = tmp_path / "sample/xenium/latest/latest_spatialdata.zarr"
    published = _write(tmp_path / "sample/xenium/register_ccf/register_ccf_out/a.geojson", [])
    assert U.find_atlas_file(latest, "a.geojson") == published
    assert U.find_atlas_file(latest, "b.geojson") is None


def test_show_atlas_regions_draws_one_layer_and_replaces_it(controller, regions_file: Path):
    assert controller.show_atlas_regions("XENIUM", regions_file, "structure") == 2
    controller.show_atlas_regions("XENIUM", regions_file, "structure")

    layers = [layer for layer in controller.viewer.layers if layer.metadata.get("atlas_dataset")]
    assert len(layers) == 1
    layer = layers[0]
    assert list(layer.features["acronym"]) == ["VISp", "cc"]
    # The small outline is drawn without a label.
    assert list(layer.features["label"]) == ["VISp", ""]
    layer.visible = False
    assert not layer.visible


def _flagged(reason: str, x: float) -> dict:
    ring = [[[x, 0], [x + 90, 0], [x + 90, 40], [x, 40], [x, 0]]]
    return _feature("flagged_tissue", "Polygon", ring, reason=reason)


def test_flagged_tissue_is_drawn_with_its_reason(controller, regions_file: Path):
    flagged = regions_file.with_name(U.ATLAS_FLAGGED_AREAS_NAME)
    _write(flagged, [_flagged("fold", 0), _flagged("altered_tissue", 200)])

    assert controller.show_atlas_regions("XENIUM", regions_file, "structure") == 2

    (layer,) = [layer for layer in controller.viewer.layers if "flagged" in layer.name.lower()]
    assert list(layer.features["reason"]) == ["fold", "altered_tissue"]
    assert list(layer.features["label"]) == ["fold", "altered tissue"]
    # Display order is (y, x).
    np.testing.assert_allclose(np.max(layer.data[1], axis=0)[-2:], [40, 290])

    _write(flagged, [])
    controller.show_atlas_regions("XENIUM", regions_file, "structure")
    assert not [layer for layer in controller.viewer.layers if "flagged" in layer.name.lower()]


def test_a_part_taken_back_from_a_flagged_area_is_not_painted(tmp_path: Path):
    hole = [[40, 40], [60, 40], [60, 60], [40, 60], [40, 40]]
    outer = [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]
    path = _write(tmp_path / "f.geojson", [_feature("flagged_tissue", "Polygon", [outer, hole], reason="fold")])

    (ring,), reasons = U.read_flagged_area_geojson(path)

    assert reasons == ["fold"]
    from napari.layers import Shapes

    mask = Shapes([ring], shape_type="polygon").to_masks(mask_shape=(100, 100))[0]
    assert mask[10, 10] and not mask[50, 50]


@pytest.mark.parametrize("answer, expected", [("Yes", "automatic"), ("No", "chosen"), ("Cancel", None)])
def test_loading_lines_offers_an_earlier_export(controller, panel, lines_file, tmp_path, monkeypatch, answer, expected):
    buttons = V.QMessageBox.StandardButton
    monkeypatch.setattr(V.QMessageBox, "question", lambda *_args: getattr(buttons, answer))
    monkeypatch.setattr(V.QFileDialog, "getOpenFileName", lambda *_args: ("chosen.geojson", ""))
    monkeypatch.setattr(panel, "_find_atlas_file_callback", lambda *_args: "automatic.geojson")

    path = panel._atlas_or_chosen_file("lines", "Load", offer_other=True)

    assert (None if path is None else path.stem) == expected


def test_flagged_tissue_stays_in_an_exported_annotation(controller, lines_file: Path):
    data = json.loads(lines_file.read_text())
    _write(lines_file, [*data["features"], _flagged("fold", 300)])
    controller.load_cortical_depth_annotations("XENIUM", lines_file)

    result = controller.validate_cortical_depth_annotations("XENIUM")

    (kept,) = [f for f in result.geojson["features"] if f["properties"]["role"] == "flagged_tissue"]
    assert kept["properties"]["reason"] == "fold"


def test_automatic_lines_load_for_editing_and_export_unchanged(controller, lines_file: Path):
    found = controller.find_atlas_file("XENIUM", U.ATLAS_CORTICAL_LINES_NAME)
    assert controller.load_cortical_depth_annotations("XENIUM", found) == 3

    result = controller.validate_cortical_depth_annotations("XENIUM")

    assert result.ok, result.errors
    exported = {f["properties"]["role"]: f for f in result.geojson["features"]}
    original = {f["properties"]["role"]: f for f in json.loads(lines_file.read_text())["features"]}
    assert set(exported) == set(original)
    for role in ("pial_boundary", "gray_white_boundary"):
        np.testing.assert_allclose(exported[role]["geometry"]["coordinates"], original[role]["geometry"]["coordinates"])
        assert exported[role]["properties"]["tissue_piece_id"] == "hemisphere_1"


def test_loading_lines_does_not_replace_drawn_shapes(controller, lines_file: Path):
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    with pytest.raises(RuntimeError, match="already hold shapes"):
        controller.load_cortical_depth_annotations("XENIUM", lines_file)


def test_drawn_lines_without_a_ribbon_still_need_the_tissue_edge():
    result = U.build_cortical_depth_annotation_geojson(
        {"pia": [np.array([[0.0, 0.0], [0.0, 1000.0]])], "wm": [np.array([[500.0, 0.0], [500.0, 1000.0]])]}
    )

    assert any("tissue-edge" in message for message in result.errors)


def _square(x0: float, y0: float, size: float = 50.0) -> np.ndarray:
    return np.array([[y0, x0], [y0, x0 + size], [y0 + size, x0 + size], [y0 + size, x0]])


def _roles(result) -> set[str]:
    return {feature["properties"]["role"] for feature in result.geojson["features"]}


def _drawing_layers(controller) -> list:
    return [layer for layer in controller.viewer.layers if layer.metadata.get("cortical_depth_role")]


@pytest.fixture
def two_hemispheres_file(tmp_path: Path) -> Path:
    features = []
    for name, x in (("hemisphere_1", 0), ("hemisphere_2", 5000)):
        ring = [[[x, 0], [x + 1000, 0], [x + 1000, 500], [x, 500], [x, 0]]]
        features += [
            _feature("pial_boundary", "LineString", [[x, 0], [x + 1000, 0]], tissue_piece_id=name),
            _feature("gray_white_boundary", "LineString", [[x, 500], [x + 1000, 500]], tissue_piece_id=name),
            _feature("cortical_ribbon", "Polygon", ring, tissue_piece_id=name),
        ]
    return _write(tmp_path / "two.geojson", features)


@pytest.fixture
def panel(controller, two_hemispheres_file: Path, monkeypatch):
    from qtpy.QtWidgets import QApplication, QFileDialog

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(two_hemispheres_file), ""))
    names = inspect.signature(V.ViewerControlPanel).parameters
    arguments = {
        name: (lambda *_args, **_kwargs: None)
        for name, parameter in names.items()
        if name.endswith("_callback") and parameter.default is inspect.Parameter.empty
    }
    arguments.update(
        create_annotation_layers_callback=controller.create_cortical_depth_annotation_layers,
        set_annotation_piece_callback=controller.set_cortical_depth_current_piece,
        load_annotations_callback=controller.load_cortical_depth_annotations,
        annotation_pieces_callback=controller.cortical_depth_pieces,
    )
    made = V.ViewerControlPanel(
        datasets=["XENIUM"],
        gene_inspector_widget=None,
        cell_type_widget=None,
        initial_dataset="XENIUM",
        **arguments,
    )
    yield made
    made.deleteLater()
    app.processEvents()


def test_the_panel_lists_and_selects_the_loaded_pieces(controller, panel):
    panel._load_annotations_button.click()

    listed = [panel._piece_combo.itemText(idx) for idx in range(panel._piece_combo.count())]
    assert {"hemisphere_1", "hemisphere_2"} <= set(listed)
    assert panel.current_annotation_piece() == "hemisphere_1"
    assert controller._current_cortical_depth_piece_id == "hemisphere_1"

    # Shapes drawn after choosing the other hemisphere belong to it.
    panel._piece_combo.setCurrentText("hemisphere_2")
    layer = controller._find_cortical_depth_annotation_layer("XENIUM", "exclusion")
    layer.add([_square(5100, 100)], shape_type="polygon")
    assert list(layer.features["tissue_piece_id"]) == ["hemisphere_2"]
    result = controller.validate_cortical_depth_annotations("XENIUM")
    assert result.ok and not any("exclusion" in message for message in result.warnings)


def test_an_exclusion_outside_its_own_piece_is_reported(controller, two_hemispheres_file: Path):
    controller.load_cortical_depth_annotations("XENIUM", two_hemispheres_file)
    layer = controller._find_cortical_depth_annotation_layer("XENIUM", "exclusion")
    layer.add([_square(100, 100), _square(5100, 100)], shape_type="polygon")

    result = controller.validate_cortical_depth_annotations("XENIUM")

    assert result.ok
    messages = [message for message in result.warnings if "exclusion" in message]
    assert len(messages) == 1
    assert messages[0].startswith("hemisphere_1: exclusion polygon 2 does not touch")


def test_an_exclusion_outside_a_piece_closed_by_the_edge_is_reported():
    shapes = {
        "side": [np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0], [0.0, 0.0]])],
        "pia": [np.array([[0.0, 0.0], [0.0, 100.0]])],
        "wm": [np.array([[60.0, 0.0], [60.0, 100.0]])],
    }
    inside = U.build_cortical_depth_annotation_geojson({**shapes, "exclusion": [_square(20, 20, 10)]})
    outside = U.build_cortical_depth_annotation_geojson({**shapes, "exclusion": [_square(20, 80, 10)]})

    assert inside.ok and outside.ok
    assert not any("does not touch the cortex" in message for message in inside.warnings)
    assert any("does not touch the cortex" in message for message in outside.warnings)


def test_atlas_outline_stands_in_for_the_tissue_edge(controller, lines_file: Path):
    controller.load_cortical_depth_annotations("XENIUM", lines_file)

    assert controller.validate_cortical_depth_annotations("XENIUM").warnings == ()


@pytest.mark.parametrize("mode", ["select", "pan_zoom"])
def test_choosing_a_piece_does_not_relabel_the_selected_shape(controller, lines_file: Path, mode: str):
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    ribbon = controller._find_cortical_depth_annotation_layer("XENIUM", "ribbon")
    ribbon.mode = mode
    ribbon.selected_data = {0}

    controller.set_cortical_depth_current_piece("XENIUM", "hemisphere_2")

    assert list(ribbon.features["tissue_piece_id"]) == ["hemisphere_1"]
    ribbon.add([np.array([[0.0, 0.0], [0.0, 9.0], [9.0, 9.0]])], shape_type="polygon")
    assert list(ribbon.features["tissue_piece_id"]) == ["hemisphere_1", "hemisphere_2"]
    ribbon.selected_data = {0}
    assert controller.apply_cortical_depth_piece_to_selection("XENIUM", "hemisphere_3") == 1
    assert list(ribbon.features["tissue_piece_id"]) == ["hemisphere_3", "hemisphere_2"]


def test_new_shapes_get_the_piece_in_the_box_after_other_shapes_were_touched(controller, lines_file: Path):
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    layer = controller._find_cortical_depth_annotation_layer("XENIUM", "exclusion")
    layer.add([_square(100, 100), _square(300, 100)], shape_type="polygon")
    controller.set_cortical_depth_current_piece("XENIUM", "hemisphere_2")

    layer.mode = "select"
    layer.selected_data = {0}
    layer.mode = "add_polygon"
    layer.add([_square(500, 100)], shape_type="polygon")
    assert list(layer.features["tissue_piece_id"]) == ["hemisphere_1", "hemisphere_1", "hemisphere_2"]

    layer.selected_data = {0}
    controller.apply_cortical_depth_piece_to_selection("XENIUM", "hemisphere_3")
    layer.selected_data = set()
    layer.add([_square(700, 100)], shape_type="polygon")
    assert list(layer.features["tissue_piece_id"])[2:] == ["hemisphere_2", "hemisphere_3"]


@pytest.mark.parametrize(
    ("kind", "end", "closed"), [("polygon", [900.0, 0.0], True), ("path", [40.0, 0.0], True), ("path", [900.0, 0.0], False)]
)
def test_a_tissue_edge_that_does_not_close_is_reported(controller, lines_file: Path, kind: str, end, closed: bool):
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    side = controller._find_cortical_depth_annotation_layer("XENIUM", "side")
    side.add([np.array([[0.0, 0.0], [0.0, 1000.0], [1000.0, 1000.0], end])], shape_type=kind)

    result = controller.validate_cortical_depth_annotations("XENIUM")

    assert result.ok
    assert any("is open" in message for message in result.warnings) is not closed


def test_a_sliver_shared_by_two_pieces_is_not_an_overlap():
    warnings: list[str] = []
    left, right = U.Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]), U.Polygon([(99.95, 0), (200, 0), (200, 100), (99.95, 100)])
    U._warn_for_overlapping_piece_polygons({"a": left, "b": right}, warnings_out=warnings)
    assert warnings == []
    U._warn_for_overlapping_piece_polygons({"a": left, "b": left}, warnings_out=warnings)
    assert len(warnings) == 1


def test_separate_export_says_that_the_atlas_outlines_are_left_out(controller, lines_file: Path, tmp_path: Path):
    statuses: list[str] = []
    controller._set_status = statuses.append
    controller.load_cortical_depth_annotations("XENIUM", lines_file)

    assert controller.export_separate_cortical_depth_annotations("XENIUM", tmp_path / "separate").ok

    assert "atlas outlines and flagged tissue left out" in statuses[-1]


def test_export_without_a_tissue_edge_warns_but_is_written(controller, lines_file: Path, tmp_path: Path):
    lines = json.loads(lines_file.read_text())["features"]
    _write(lines_file, [feature for feature in lines if feature["properties"]["role"] != "atlas_brain"])
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    out = tmp_path / "export.geojson"

    result = controller.export_cortical_depth_annotations("XENIUM", out)
    assert result.ok and out.is_file()
    assert any("alignment" in message and "spatial-gene" in message for message in result.warnings)

    side = controller._find_cortical_depth_annotation_layer("XENIUM", "side")
    side.add([np.array([[-10.0, -10.0], [-10.0, 1010.0], [510.0, 1010.0]])], shape_type="path")
    result = controller.validate_cortical_depth_annotations("XENIUM")
    assert result.ok and not any("tissue-edge" in message for message in result.warnings)


@pytest.mark.parametrize("discard", ["shapes", "layers", "reload"])
def test_atlas_outlines_go_with_the_loaded_shapes(controller, lines_file: Path, discard: str):
    statuses: list[str] = []
    controller._set_status = statuses.append
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    assert controller.validate_cortical_depth_annotations("XENIUM").has_atlas_outlines
    assert "atlas outlines included" in statuses[-1]

    if discard == "reload":
        controller._clear_gene_inspector_states = lambda: None
        controller._clear_layers()
    for layer in _drawing_layers(controller):
        if discard == "shapes":
            layer.selected_data = set(range(len(layer.data)))
            layer.remove_selected()
        else:
            controller.viewer.layers.remove(layer)
    controller.create_cortical_depth_annotation_layers("XENIUM")
    pia = controller._find_cortical_depth_annotation_layer("XENIUM", "pia")
    pia.add([np.array([[0.0, 0.0], [0.0, 1000.0]])], shape_type="path")

    result = controller.validate_cortical_depth_annotations("XENIUM")
    assert _roles(result) == {"pial_boundary"}
    assert "atlas outlines" not in statuses[-1]


def test_atlas_outlines_stay_while_a_loaded_shape_is_left(controller, lines_file: Path):
    controller.load_cortical_depth_annotations("XENIUM", lines_file)
    ribbon = controller._find_cortical_depth_annotation_layer("XENIUM", "ribbon")
    ribbon.selected_data = {0}
    ribbon.remove_selected()
    pia = controller._find_cortical_depth_annotation_layer("XENIUM", "pia")
    pia.data = [np.array([[5.0, 0.0], [5.0, 1000.0]])]

    assert "atlas_brain" in _roles(controller.validate_cortical_depth_annotations("XENIUM"))


def test_validation_message_mentions_the_atlas_outlines(controller, panel, lines_file: Path, monkeypatch):
    messages: list[str] = []
    monkeypatch.setattr(V.QMessageBox, "information", lambda _parent, _title, text: messages.append(text))
    controller.load_cortical_depth_annotations("XENIUM", lines_file)

    panel._show_annotation_validation_result(
        "Validate Annotations", controller.validate_cortical_depth_annotations("XENIUM")
    )

    assert "atlas match are included" in messages[0]


def test_dark_atlas_colors_are_raised_but_keep_their_hue():
    colors = U.lighten_colors(["#08858C", "#FF7080"])

    assert colors[0].max() == 1.0 and colors[0, :3].max() == pytest.approx(0.75)
    assert colors[0, 1] / colors[0, 2] == pytest.approx(0x85 / 0x8C)
    np.testing.assert_allclose(colors[1, :3], np.array([0xFF, 0x70, 0x80]) / 255)
