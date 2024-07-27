"""Static validation of the Tableau workbook, using only the standard-library XML parser.

Checks, with a message per problem:

* every field a formula, sheet or filter references is a column of the data source's CSV header or
  a calculated field of that data source;
* calculated-field captions equal the registry, and each registry field is present;
* data sources, worksheets and the dashboard are the ones the registry names, and dashboard zones
  point at worksheets that exist;
* no path in the workbook is absolute and no data directory leaves the workbook's folder.

When the CSV extracts are present their real header is used; otherwise the registry schema, which
the exporter writes, stands in for it.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .calc import referenced_fields
from .registry import (
    CALC_CAPTIONS,
    CALCULATED_FIELDS,
    CSV_FILES,
    DASHBOARD,
    EXPORT_SCHEMAS,
    SHEET_RULES,
    WORKSHEETS,
)

ABSOLUTE_PATH = re.compile(r"^(/|\\|[A-Za-z]:[\\/])|[/\\](?:Users|home)[/\\]|file:")
SHELF_ITEM = re.compile(r"\[([^\]]+)\]\.\[([^\]]+)\]")
SHELF_REF = re.compile(r"\[[^\]]+\]\.\[[^\]]+\]")


def _header(csv_dir: Path | None, name: str) -> tuple[list[str], str]:
    """Column names of a data source's CSV, and where they came from."""
    if csv_dir is not None:
        path = csv_dir / CSV_FILES[name]
        if path.is_file():
            with path.open(newline="") as fh:
                return next(csv.reader(fh), []), str(path)
    return [c for c, _ in EXPORT_SCHEMAS[name]], "the registry schema"


def _calc_columns(element: ET.Element) -> list[ET.Element]:
    return [c for c in element.iter("column") if c.find("calculation") is not None]


def validate_twb(path: Path, csv_dir: Path | None = None) -> list[str]:
    """Return the list of problems; an empty list means the workbook is valid."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return [f"cannot read workbook: {exc}"]

    problems: list[str] = []

    for el in root.iter():
        for attr, value in el.attrib.items():
            if attr != "formula" and ABSOLUTE_PATH.search(value):
                problems.append(f"absolute path in <{el.tag} {attr}>: {value!r}")
    for conn in root.iter("connection"):
        directory = conn.get("directory")
        if directory is not None and ".." in Path(directory).parts:
            problems.append(f"data directory {directory!r} leaves the workbook folder")

    sources = {ds.get("name", ""): ds for ds in root.findall("./datasources/datasource")}
    by_caption = {ds.get("caption", ""): ds for ds in sources.values()}
    for expected in EXPORT_SCHEMAS:
        if expected not in by_caption:
            problems.append(f"data source {expected!r} is missing")
    for caption in by_caption:
        if caption not in EXPORT_SCHEMAS:
            problems.append(f"data source {caption!r} is not one of {sorted(EXPORT_SCHEMAS)}")

    # name -> (caption, header columns, calculated names, calculated captions)
    scope: dict[str, tuple[str, set[str], set[str]]] = {}
    for ds_name, ds in sources.items():
        caption = ds.get("caption", "")
        if caption not in EXPORT_SCHEMAS:
            continue
        header, origin = _header(csv_dir, caption)
        conn = ds.find(".//connection[@class='textscan']")
        if conn is None:
            problems.append(f"data source {caption!r} has no textscan connection")
        elif conn.get("filename") != CSV_FILES[caption]:
            problems.append(
                f"data source {caption!r} reads {conn.get('filename')!r}, expected "
                f"{CSV_FILES[caption]!r}"
            )
        for col in ds.findall(".//relation/columns/column"):
            if col.get("name") not in header:
                problems.append(
                    f"data source {caption!r} declares column {col.get('name')!r}, which is not "
                    f"in the header of {CSV_FILES[caption]} ({origin})"
                )
        scope[ds_name] = (caption, set(header), set())

    for ds_name, ds in sources.items():
        if ds_name not in scope:
            continue
        caption, header, _ = scope[ds_name]
        calcs = _calc_columns(ds)
        names = {c.get("name", "").strip("[]") for c in calcs}
        captions = {c.get("caption", "") for c in calcs}
        _check_calcs(calcs, caption, header, names | captions, problems)
        registry = {f.caption for f in CALCULATED_FIELDS if f.datasource == caption}
        for missing in sorted(registry - captions):
            problems.append(
                f"data source {caption!r}: registry calculated field {missing!r} is missing"
            )
        scope[ds_name] = (caption, header, names | captions)

    for sheet in root.findall("./worksheets/worksheet"):
        _check_sheet(sheet, scope, problems)
    found = {s.get("name") for s in root.findall("./worksheets/worksheet")}
    for name in WORKSHEETS:
        if name not in found:
            problems.append(f"worksheet {name!r} is missing")
    for name in sorted(n for n in found if n not in WORKSHEETS):
        problems.append(f"worksheet {name!r} is not in the registry")

    dashboards = {d.get("name"): d for d in root.findall("./dashboards/dashboard")}
    if DASHBOARD not in dashboards:
        problems.append(f"dashboard {DASHBOARD!r} is missing")
    for dash_name, dash in dashboards.items():
        for zone in dash.iter("zone"):
            zone_name = zone.get("name")
            if zone_name is not None and zone_name not in found:
                problems.append(
                    f"dashboard {dash_name!r} places worksheet {zone_name!r}, which does not exist"
                )
    return problems


def _check_calcs(
    calcs: list[ET.Element],
    caption: str,
    header: set[str],
    known: set[str],
    problems: list[str],
) -> None:
    for calc in calcs:
        field = calc.get("caption") or calc.get("name", "")
        if field not in CALC_CAPTIONS:
            problems.append(
                f"data source {caption!r}: calculated field caption {field!r} is not in the "
                f"registry (expected one of {', '.join(CALC_CAPTIONS)})"
            )
        formula = calc.find("calculation").get("formula", "")  # type: ignore[union-attr]
        for ref in referenced_fields(formula):
            if ref not in header and ref not in known:
                problems.append(
                    f"data source {caption!r}: calculated field {field!r} references [{ref}], "
                    f"which is not a column of {CSV_FILES.get(caption, caption)} or a "
                    "calculated field"
                )


def _check_sheet(
    sheet: ET.Element, scope: dict[str, tuple[str, set[str], set[str]]], problems: list[str]
) -> None:
    name = sheet.get("name")
    for deps in sheet.iter("datasource-dependencies"):
        ds_name = deps.get("datasource", "")
        if ds_name not in scope:
            problems.append(f"worksheet {name!r} depends on unknown data source {ds_name!r}")
            continue
        caption, header, calcs = scope[ds_name]
        _check_calcs(_calc_columns(deps), caption, header, calcs, problems)
        for el in deps:
            if el.tag == "column-instance":
                ref = el.get("column", "").strip("[]")
            elif el.tag == "column" and el.find("calculation") is None:
                ref = el.get("name", "").strip("[]")
            else:
                continue
            if ref not in header and ref not in calcs:
                problems.append(
                    f"worksheet {name!r} uses [{ref}], which is not a column of "
                    f"{CSV_FILES.get(caption, caption)} or a calculated field"
                )
    _check_rules(sheet, scope, problems)
    for shelf in (*sheet.iter("rows"), *sheet.iter("cols")):
        for ds_name, instance in SHELF_ITEM.findall(shelf.text or ""):
            if ds_name not in scope:
                problems.append(
                    f"worksheet {name!r} shelf points at unknown data source {ds_name!r}"
                )
                continue
            _, header, calcs = scope[ds_name]
            parts = instance.split(":")
            ref = parts[1] if len(parts) == 3 else instance
            if ref not in header and ref not in calcs:
                problems.append(f"worksheet {name!r} shelf uses [{ref}], which does not exist")


def _instance_column(reference: str) -> str:
    """Column of a '[datasource].[derivation:column:suffix]' reference."""
    inner = reference.rsplit(".[", 1)[-1].strip("[]")
    parts = inner.split(":")
    return parts[1] if len(parts) == 3 else inner


def _check_rules(
    sheet: ET.Element, scope: dict[str, tuple[str, set[str], set[str]]], problems: list[str]
) -> None:
    name = sheet.get("name", "")
    rule = SHEET_RULES.get(name)
    if rule is None:
        return
    axis, order = rule["sorted"]
    shelves = " ".join((s.text or "") for s in (*sheet.iter("rows"), *sheet.iter("cols")))
    on_shelf = any(_instance_column(m) == axis for m in SHELF_REF.findall(shelves))
    sorts = [
        s for s in sheet.iter("computed-sort") if _instance_column(s.get("column", "")) == axis
    ]
    if not on_shelf:
        problems.append(f"worksheet {name!r} does not place {axis!r} on a shelf")
    elif not sorts:
        problems.append(
            f"worksheet {name!r}: axis {axis!r} has no sort, so Tableau orders it alphabetically; "
            f"it must be sorted by {order!r}"
        )
    elif any(_instance_column(s.get("using", "")) != order for s in sorts):
        used = ", ".join(_instance_column(s.get("using", "")) for s in sorts)
        problems.append(f"worksheet {name!r}: axis {axis!r} is sorted by {used!r}, not {order!r}")
    shown = {_instance_column(ci.get("column", "")) for ci in sheet.iter("column-instance")}
    for column in rule["uses"]:
        if column not in shown:
            problems.append(f"worksheet {name!r} does not show [{column}]")
