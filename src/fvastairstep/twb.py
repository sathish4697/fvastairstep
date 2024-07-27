"""Write `tableau/fvastairstep.twb`, a Tableau workbook over the three CSV extracts.

One text-scan data source per CSV, each with a relative directory so the workbook opens wherever
the repository is cloned. Calculated fields and sheet names come from `registry.py`. The XML is
plain text, so it is validated statically (see `twb_validate.py`); it is not opened in Tableau by
the test suite.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

from .registry import (
    CALCULATED_FIELDS,
    CSV_FILES,
    DASHBOARD,
    EXPORT_SCHEMAS,
    WORKSHEETS,
    CalcField,
)

VERSION = "18.1"
DATA_DIRECTORY = "data"

REMOTE_TYPE = {"string": "129", "integer": "20", "real": "5"}
# Integer columns that are categories, not quantities to add up.
DIMENSION_INTEGERS = {
    "key_account",
    "target_week",
    "promo",
    "lag",
    "step_order",
    "creation_week",
    "wmape_rank",
}


def _digest(text: str, n: int = 30) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:n]


def datasource_id(name: str) -> str:
    return f"federated.{_digest(name)}"


def calc_name(field: CalcField) -> str:
    return f"Calculation_{int(_digest(field.caption, 15), 16) % 10**19:019d}"


def _sub(parent: ET.Element, tag: str, **attrs: str) -> ET.Element:
    return ET.SubElement(parent, tag, {k.replace("__", "-"): v for k, v in attrs.items()})


def _is_dimension(name: str, datatype: str) -> bool:
    return datatype == "string" or (datatype == "integer" and name in DIMENSION_INTEGERS)


def _column_role(name: str, datatype: str) -> tuple[str, str]:
    if datatype == "string":
        return "dimension", "nominal"
    if _is_dimension(name, datatype):
        return "dimension", "ordinal"
    return "measure", "quantitative"


def _calc_column(parent: ET.Element, field: CalcField) -> None:
    col = _sub(
        parent,
        "column",
        caption=field.caption,
        datatype="real",
        default__format=field.number_format,
        name=f"[{calc_name(field)}]",
        role="measure",
        type="quantitative",
    )
    _sub(col, "calculation", **{"class": "tableau"}, formula=field.formula)


def _datasource(parent: ET.Element, name: str) -> None:
    ds_id = datasource_id(name)
    conn_id = f"textscan.{_digest(name)}"
    ds = _sub(parent, "datasource", caption=name, inline="true", name=ds_id, version=VERSION)
    conn = _sub(ds, "connection", **{"class": "federated"})
    named = _sub(_sub(conn, "named-connections"), "named-connection", caption="data", name=conn_id)
    _sub(
        named,
        "connection",
        **{"class": "textscan"},
        directory=DATA_DIRECTORY,
        filename=CSV_FILES[name],
        password="",
        server="",
    )
    relation = _sub(
        conn,
        "relation",
        connection=conn_id,
        name=CSV_FILES[name],
        table=f"[{name}#csv]",
        type="table",
    )
    cols = _sub(
        relation,
        "columns",
        **{"character-set": "UTF-8"},
        header="yes",
        locale="en_US",
        separator=",",
    )
    records = _sub(conn, "metadata-records")
    for ordinal, (col, datatype) in enumerate(EXPORT_SCHEMAS[name]):
        _sub(cols, "column", datatype=datatype, name=col, ordinal=str(ordinal))
        rec = _sub(records, "metadata-record", **{"class": "column"})
        for tag, text in (
            ("remote-name", col),
            ("remote-type", REMOTE_TYPE[datatype]),
            ("local-name", f"[{col}]"),
            ("parent-name", f"[{CSV_FILES[name]}]"),
            ("remote-alias", col),
            ("ordinal", str(ordinal)),
            ("local-type", datatype),
            ("aggregation", "Count" if _is_dimension(col, datatype) else "Sum"),
            ("contains-null", "true"),
        ):
            _sub(rec, tag).text = text
    _sub(ds, "aliases", enabled="yes")
    for col, datatype in EXPORT_SCHEMAS[name]:
        if datatype != "string" and _is_dimension(col, datatype):
            _sub(ds, "column", datatype=datatype, name=f"[{col}]", role="dimension", type="ordinal")
    for field in CALCULATED_FIELDS:
        if field.datasource == name:
            _calc_column(ds, field)


# One entry per worksheet: data source, shelves, encodings, filters and an optional sort.
# Shelf items are ("dim", column), ("sum", column) or ("calc", caption). `sort` is
# (dimension, order column): the dimension is ordered by the minimum of the order column, because
# Tableau would otherwise sort the steps alphabetically and shuffle the staircase.
SHEETS = {
    "Stairstep": {
        "datasource": "stairstep_summary",
        "cols": [("dim", "step")],
        "rows": [
            ("sum", "fva_vs_prior"),
            ("sum", "fva_vs_prior_lo"),
            ("sum", "fva_vs_prior_hi"),
        ],
        "color": ("dim", "verdict"),
        "text": ("dim", "verdict"),
        "mark": "Bar",
        "filters": [("lag", "2"), ("scope", "overall")],
        "sort": ("step", "step_order"),
    },
    "FVA by Family": {
        "datasource": "forecast_eval",
        "cols": [("dim", "step")],
        "rows": [("dim", "family")],
        "text": ("calc", "WMAPE"),
        "color": ("calc", "FVA vs Prior Step"),
        "tooltip": [("calc", "Bias %"), ("calc", "FVA vs Naive")],
        "mark": "Square",
        "filters": [("lag", "2")],
        "sort": ("step", "step_order"),
    },
    "Override Direction": {
        "datasource": "override_log",
        "cols": [("dim", "direction")],
        "rows": [("calc", "Override Hit Rate")],
        "color": ("dim", "size_class"),
        "mark": "Bar",
        "filters": [("lag", "2")],
    },
    "Lag Sensitivity": {
        "datasource": "stairstep_summary",
        "cols": [("dim", "lag")],
        "rows": [("sum", "wmape")],
        "color": ("dim", "step"),
        "text": ("dim", "wmape_rank"),
        "mark": "Line",
        "filters": [("scope", "overall")],
    },
}


def _instance(kind: str, ref: str, datasource: str) -> tuple[str, str, str]:
    """(instance name, source column, column-instance derivation) for a shelf item."""
    if kind == "calc":
        field = next(f for f in CALCULATED_FIELDS if f.caption == ref)
        return f"usr:{calc_name(field)}:qk", f"[{calc_name(field)}]", "User"
    datatype = dict(EXPORT_SCHEMAS[datasource])[ref]
    if kind == "sum":
        return f"sum:{ref}:qk", f"[{ref}]", "Sum"
    if kind == "min":
        return f"min:{ref}:qk", f"[{ref}]", "Min"
    suffix = "nk" if datatype == "string" else "ok"
    return f"none:{ref}:{suffix}", f"[{ref}]", "None"


def _worksheet(parent: ET.Element, name: str, spec: dict) -> None:
    source = spec["datasource"]
    ds_id = datasource_id(source)
    schema = dict(EXPORT_SCHEMAS[source])
    sheet = _sub(parent, "worksheet", name=name)
    table = _sub(sheet, "table")
    view = _sub(table, "view")
    _sub(_sub(view, "datasources"), "datasource", caption=source, name=ds_id)

    shelf_items = [*spec["cols"], *spec["rows"]]
    for key in ("color", "text"):
        if key in spec:
            shelf_items.append(spec[key])
    shelf_items.extend(spec.get("tooltip", []))
    if "sort" in spec:
        shelf_items.append(("min", spec["sort"][1]))
    filters = []
    for column, value in spec["filters"]:
        suffix = "nk" if schema[column] == "string" else "ok"
        filters.append((column, value, f"none:{column}:{suffix}", schema[column] == "string"))

    deps = _sub(view, "datasource-dependencies", datasource=ds_id)
    seen: set[str] = set()
    instances = []
    for kind, ref in [*shelf_items, *[("dim", f[0]) for f in filters]]:
        inst, column, derivation = _instance(kind, ref, source)
        if inst in seen:
            continue
        seen.add(inst)
        instances.append((inst, column, derivation))
        if kind == "calc":
            _calc_column(deps, next(f for f in CALCULATED_FIELDS if f.caption == ref))
        elif not any(c.get("name") == column for c in deps.findall("column")):
            role, typ = _column_role(ref, schema[ref])
            _sub(deps, "column", datatype=schema[ref], name=column, role=role, type=typ)
    for inst, column, derivation in instances:
        typ = (
            "quantitative"
            if inst.endswith(":qk")
            else ("nominal" if inst.endswith(":nk") else "ordinal")
        )
        _sub(
            deps,
            "column-instance",
            column=column,
            derivation=derivation,
            name=f"[{inst}]",
            pivot="key",
            type=typ,
        )
    for _column, value, instance, is_string in filters:
        flt = _sub(view, "filter", **{"class": "categorical"}, column=f"[{ds_id}].[{instance}]")
        member = f'"{value}"' if is_string else value
        _sub(flt, "groupfilter", function="member", level=f"[{instance}]", member=member)
    slices = _sub(view, "slices")
    for _, _, instance, _ in filters:
        _sub(slices, "column").text = f"[{ds_id}].[{instance}]"
    if "sort" in spec:
        axis, order = spec["sort"]
        _sub(
            view,
            "computed-sort",
            column=f"[{ds_id}].[{_instance('dim', axis, source)[0]}]",
            direction="ASC",
            using=f"[{ds_id}].[{_instance('min', order, source)[0]}]",
        )
    _sub(view, "aggregation", value="true")
    _sub(table, "style")

    def ref_of(item: tuple[str, str]) -> str:
        return f"[{ds_id}].[{_instance(item[0], item[1], source)[0]}]"

    measures = [i for i in spec["rows"] if i[0] != "dim"]
    panes = _sub(table, "panes")
    for n in range(len(measures) if len(measures) > 1 else 1):
        attrs = {"selection-relaxation-option": "selection-relaxation-allow"}
        if len(measures) > 1:
            attrs["y-axis-name"] = ref_of(measures[n])
        pane = _sub(panes, "pane", **attrs)
        _sub(_sub(pane, "view"), "breakdown", value="auto")
        _sub(pane, "mark", **{"class": spec["mark"] if n == 0 else "Circle"})
        encodings = _sub(pane, "encodings")
        if n == 0:
            for key in ("color", "text"):
                if key in spec:
                    _sub(encodings, key, column=ref_of(spec[key]))
            for item in spec.get("tooltip", []):
                _sub(encodings, "tooltip", column=ref_of(item))

    def shelf(items: list[tuple[str, str]]) -> str:
        names = [ref_of(i) for i in items]
        if len(names) == 1:
            return names[0]
        if all(i[0] != "dim" for i in items):
            return "(" + " + ".join(names) + ")"  # several measures: one pane each
        return " / ".join(names)  # nested dimensions

    _sub(table, "rows").text = shelf(spec["rows"])
    _sub(table, "cols").text = shelf(spec["cols"])


def _dashboard(parent: ET.Element) -> None:
    dash = _sub(parent, "dashboard", name=DASHBOARD)
    _sub(dash, "style")
    _sub(
        dash,
        "size",
        maxheight="900",
        maxwidth="1400",
        minheight="900",
        minwidth="1400",
        **{"sizing-mode": "fixed"},
    )
    zones = _sub(dash, "zones")
    root = _sub(
        zones, "zone", h="100000", id="4", w="100000", x="0", y="0", **{"type-v2": "layout-basic"}
    )
    ids = iter(range(5, 100))
    for r in range(2):
        row = _sub(
            root,
            "zone",
            h="49000",
            id=str(next(ids)),
            param="horz",
            w="98000",
            x="1000",
            y=str(1000 + r * 49000),
            **{"type-v2": "layout-flow"},
        )
        for c in range(2):
            sheet = WORKSHEETS[r * 2 + c]
            _sub(
                row,
                "zone",
                h="100000",
                id=str(next(ids)),
                name=sheet,
                w="49000",
                x=str(c * 49000),
                y="0",
            )


def _windows(parent: ET.Element) -> None:
    windows = _sub(parent, "windows", **{"source-height": "30"})
    for name in WORKSHEETS:
        win = _sub(windows, "window", **{"class": "worksheet"}, name=name)
        cards = _sub(win, "cards")
        left = _sub(cards, "edge", name="left")
        strip = _sub(left, "strip", size="160")
        for card in ("pages", "filters", "marks"):
            _sub(strip, "card", type=card)
        top = _sub(cards, "edge", name="top")
        for card in ("columns", "rows", "title"):
            _sub(_sub(top, "strip", size="2147483647"), "card", type=card)
        _sub(win, "viewpoint")
    dash = _sub(windows, "window", **{"class": "dashboard"}, maximized="true", name=DASHBOARD)
    viewpoints = _sub(dash, "viewpoints")
    for name in WORKSHEETS:
        _sub(viewpoints, "viewpoint", name=name)
    _sub(dash, "active", id="-1")


def build_workbook() -> ET.Element:
    root = ET.Element(
        "workbook",
        {
            "original-version": VERSION,
            "source-build": "2024.1.0 (20241.24.0301.1327)",
            "source-platform": "mac",
            "version": VERSION,
            "xmlns:user": "http://www.tableausoftware.com/xml/user",
        },
    )
    _sub(root, "preferences")
    sources = _sub(root, "datasources")
    for name in EXPORT_SCHEMAS:
        _datasource(sources, name)
    sheets = _sub(root, "worksheets")
    for name in WORKSHEETS:
        _worksheet(sheets, name, SHEETS[name])
    _dashboard(_sub(root, "dashboards"))
    _windows(root)
    return root


def workbook_xml() -> str:
    root = build_workbook()
    ET.indent(root, space="  ")
    return (
        "<?xml version='1.0' encoding='utf-8' ?>\n" + ET.tostring(root, encoding="unicode") + "\n"
    )


def write_twb(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(workbook_xml(), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_twb(Path("tableau/fvastairstep.twb")))
