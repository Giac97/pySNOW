"""Results panel of a saved structure map ("pysnow_results": "structure_map")."""


def make_panel(window, data, path):
    from snow.gui.app.structure_map import StructureMapPanel
    from snow.gui.core.structure_map import from_json
    return "Structure map", StructureMapPanel(window, from_json(data), path)
