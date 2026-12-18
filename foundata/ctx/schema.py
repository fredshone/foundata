"""The context schema: for every attribute column, which context it
depends on and how inference gets it for a new location and time.

The schema lives in ``configs/core/template.yaml``, next to each
column's dtype and description:

- ``context``: the kinds of context the value depends on, any of
  ``survey`` (from the travel survey), ``location``, ``year``, ``month``
  and ``date``. Weather is ``[location, date]``; population density
  ``[location, year]``; age ``[survey]``.
- ``inference``: how inference gets the value (``INFERENCE``).
- ``at_inference``: the details, where there are any.
- ``units``, and ``min`` and ``max``: the feasible range of any input
  (bins reach to it: ``foundata.bins``).

``write`` puts ``schema.json`` (for code) and ``SCHEMA.md`` (for people)
in a folder; ``docs/context_schema.md`` is the same Markdown.
"""

import json
from pathlib import Path

from foundata import utils

VERSION = 1
CONTEXT_TYPES = ("survey", "location", "year", "month", "date")
INFERENCE = {
    "input": "Given by the user: it describes the person or household.",
    "query": "Taken from the query: its location or date.",
    "lookup": (
        "Read from the context package at the location (and year or "
        "month); no downloads."
    ),
    "compute": "Computed from the location and date by foundata code.",
    "input_or_default": (
        "Given by the user; if not, a default from the context package."
    ),
    "none": "Not a condition of the model.",
}
GROUPS = (
    (
        "Survey",
        lambda c, e: [t for t, on in e["context"].items() if on] == ["survey"],
    ),
    ("Query", lambda c, e: e["inference"] == "query"),
    ("Location context (lctx_)", lambda c, e: c.startswith("lctx_")),
    ("WorldTensor (wt_)", lambda c, e: c.startswith("wt_")),
    ("Daily context (dctx_)", lambda c, e: c.startswith("dctx_")),
    ("Other survey values", lambda c, e: True),
)
DOC = Path(__file__).resolve().parents[2] / "docs" / "context_schema.md"


def problems(attributes: dict | None = None) -> list[str]:
    """What is missing or wrong in the schema fields of *attributes*
    (default: the template's)."""
    attributes = attributes or utils.get_template_attributes()
    out = []
    for col, e in attributes.items():
        ctx = e.get("context")
        if not ctx or not set(ctx) <= set(CONTEXT_TYPES):
            out.append(f"{col}: context {ctx!r} not a list of {CONTEXT_TYPES}")
        if e.get("inference") not in INFERENCE:
            out.append(f"{col}: inference {e.get('inference')!r}")
        if ctx and "survey" not in ctx and e.get("inference") == "input":
            out.append(f"{col}: not survey context but given by the user")
    return out


def columns(attributes: dict | None = None) -> dict[str, dict]:
    """Every attribute column's schema entry: ``dtype``, ``context`` (a
    yes/no per ``CONTEXT_TYPES``), ``inference``, ``at_inference``,
    ``units``, ``min``, ``max``, ``values`` (a category set) and
    ``description``."""
    attributes = attributes or utils.get_template_attributes()
    bad = problems(attributes)
    if bad:
        raise ValueError("context schema: " + "; ".join(bad))
    out = {}
    for col, e in attributes.items():
        out[col] = {
            "dtype": e["dtype"],
            "context": {t: t in e["context"] for t in CONTEXT_TYPES},
            "inference": e["inference"],
            "at_inference": e.get("at_inference"),
            "units": e.get("units"),
            "min": e.get("min"),
            "max": e.get("max"),
            "values": e.get("set"),
            "description": e.get("description"),
        }
    return out


def feasible(col: str) -> tuple[float | None, float | None]:
    """The lowest and highest value *col* can take (None: open)."""
    e = utils.get_template_attributes().get(col) or {}
    return e.get("min"), e.get("max")


def units(col: str) -> str | None:
    return (utils.get_template_attributes().get(col) or {}).get("units")


def to_json() -> dict:
    return {
        "version": VERSION,
        "context_types": list(CONTEXT_TYPES),
        "inference": INFERENCE,
        "columns": columns(),
    }


def _range(e: dict) -> str:
    if e["values"]:
        return ", ".join(map(str, e["values"]))
    if e["dtype"] in ("bool", "boolean"):
        return "true, false"
    if e["min"] is None and e["max"] is None:
        return ""
    if e["max"] is None:
        return f"{e['min']} or more"
    if e["min"] is None:
        return f"up to {e['max']}"
    return f"{e['min']} to {e['max']}"


def _cell(s) -> str:
    return "" if s is None else str(s).replace("|", "\\|")


def markdown() -> str:
    """The schema as Markdown tables, one per group of columns."""
    cols = columns()
    lines = [
        "# Context schema",
        "",
        "Every attribute column: the context it depends on and how "
        "inference gets it for a new location and time. Generated from "
        "`configs/core/template.yaml` by `foundata ctx schema`; do not edit.",
        "",
        "**Context** (yes/no each): "
        "**S**urvey (from the travel survey), **L**ocation, **Y**ear, "
        "**M**onth, **D**ate. Weather is L and D; population density L "
        "and Y; age S only.",
        "",
        "**Inference**:",
        "",
        *[f"- `{k}`: {v}" for k, v in INFERENCE.items()],
        "",
        "**Range**: the feasible values of any input (numbers), or the "
        "categories. Binned columns' end bins reach to it (`bins.json`).",
        "",
    ]
    left = dict(cols)
    for title, test in GROUPS:
        group = {c: e for c, e in left.items() if test(c, e)}
        if not group:
            continue
        for c in group:
            del left[c]
        lines += [
            f"## {title}",
            "",
            "| Column | S | L | Y | M | D | Units | Range | Inference | At inference |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c, e in group.items():
            flags = ["yes" if e["context"][t] else "" for t in CONTEXT_TYPES]
            lines.append(
                f"| `{c}` | "
                + " | ".join(flags)
                + f" | {_cell(e['units'])} | {_cell(_range(e))} | "
                f"{e['inference']} | {_cell(e['at_inference'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def write(dest: Path) -> list[str]:
    """Write ``schema.json`` and ``SCHEMA.md`` to *dest*; their names."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "schema.json").write_text(
        json.dumps(to_json(), indent=2, ensure_ascii=False)
    )
    (dest / "SCHEMA.md").write_text(markdown())
    return ["schema.json", "SCHEMA.md"]
