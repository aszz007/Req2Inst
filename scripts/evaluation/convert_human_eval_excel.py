"""Offline Excel (.xlsx) / CSV to anonymized JSON converter for Req2Inst human evaluation.

Converts local evaluation spreadsheets (e.g., downloaded from Zenodo record 24889963)
into the strictly anonymized numeric JSON format consumed by:
  scripts/evaluation/human_eval_stats.py

Privacy & validation guarantees:
  1. Strict allow-list: only anonymous rater IDs, method names, item IDs, allowed
     dimensions (Clarity, Completeness, Usability), and numeric 1-5 scores are kept.
     All non-allowlisted columns (timestamps, contact fields, regions, comments, etc.)
     are dropped and never logged or emitted.
  2. Consistent rater ordering across every method and dimension.
  3. Explicit validation errors for unknown/missing dimensions, missing or out-of-range
     scores, duplicate (rater, method, item, dimension) or duplicate rater rows, and
     mismatched rater sets across methods.
  4. Pure-stdlib .xlsx reader (zipfile + XML) with no mandatory external Excel driver
     (uses openpyxl only if explicitly available; works offline out of the box).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALLOWED_DIMENSIONS = ("Clarity", "Completeness", "Usability")
_XLSX_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_COL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_rows(path: Path, sheet: Optional[str | int] = None) -> List[Dict[str, Any]]:
    """Read an .xlsx worksheet into a list of row dicts using only Python stdlib."""
    with zipfile.ZipFile(path, "r") as zf:
        # 1. Shared strings table (optional)
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("main:si", _XLSX_NS):
                parts = [t.text or "" for t in si.findall(".//main:t", _XLSX_NS)]
                shared_strings.append("".join(parts))

        # 2. Resolve worksheet XML path via workbook.xml + rels
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets_el = wb_root.findall(".//main:sheets/main:sheet", _XLSX_NS)
        if not sheets_el:
            raise ValueError(f"No worksheets found in {path}")

        rels_map: Dict[str, str] = {}
        rels_path = "xl/_rels/workbook.xml.rels"
        if rels_path in zf.namelist():
            rels_root = ET.fromstring(zf.read(rels_path))
            for rel in rels_root:
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target", "")
                if rid:
                    rels_map[rid] = target

        selected_el = None
        if sheet is None:
            selected_el = sheets_el[0]
        elif isinstance(sheet, int):
            if sheet < 0 or sheet >= len(sheets_el):
                raise ValueError(f"Sheet index {sheet} out of range (0..{len(sheets_el) - 1})")
            selected_el = sheets_el[sheet]
        else:
            for el in sheets_el:
                if el.attrib.get("name") == sheet:
                    selected_el = el
                    break
            if selected_el is None:
                avail = [el.attrib.get("name") for el in sheets_el]
                raise ValueError(f"Sheet '{sheet}' not found in {path}. Available: {avail}")

        rel_id = selected_el.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        target = rels_map.get(rel_id or "", "worksheets/sheet1.xml").lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"
        if target not in zf.namelist():
            raise ValueError(f"Worksheet target '{target}' missing in {path}")

        # 3. Parse rows and cells
        ws_root = ET.fromstring(zf.read(target))
        raw_rows: List[List[Any]] = []
        for row_el in ws_root.findall(".//main:sheetData/main:row", _XLSX_NS):
            row_cells: Dict[int, Any] = {}
            max_col = -1
            for c_el in row_el.findall("main:c", _XLSX_NS):
                ref = c_el.attrib.get("r", "")
                m = _COL_REF_RE.match(ref)
                col_idx = _col_letters_to_index(m.group(1)) if m else (max_col + 1)
                max_col = max(max_col, col_idx)
                ctype = c_el.attrib.get("t", "")
                val: Any = None
                if ctype == "s":
                    v_el = c_el.find("main:v", _XLSX_NS)
                    if v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                elif ctype == "inlineStr":
                    parts = [t.text or "" for t in c_el.findall(".//main:t", _XLSX_NS)]
                    val = "".join(parts)
                elif ctype == "b":
                    v_el = c_el.find("main:v", _XLSX_NS)
                    val = (v_el.text == "1") if v_el is not None else None
                else:
                    v_el = c_el.find("main:v", _XLSX_NS)
                    if v_el is not None and v_el.text is not None:
                        txt = v_el.text.strip()
                        if ctype == "str":
                            val = txt
                        else:
                            try:
                                val = float(txt)
                            except ValueError:
                                val = txt
                row_cells[col_idx] = val
            if max_col >= 0:
                raw_rows.append([row_cells.get(i) for i in range(max_col + 1)])

    if not raw_rows:
        return []
    headers = [str(h).strip() if h is not None else "" for h in raw_rows[0]]
    records: List[Dict[str, Any]] = []
    for row in raw_rows[1:]:
        if all(cell is None or (isinstance(cell, str) and not cell.strip()) for cell in row):
            continue
        rec = {}
        for i, h in enumerate(headers):
            if h:
                rec[h] = row[i] if i < len(row) else None
        records.append(rec)
    return records


def read_table_rows(path: Path, sheet: Optional[str | int] = None) -> List[Dict[str, Any]]:
    """Read either .xlsx or .csv into a list of row dicts."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return read_xlsx_rows(path, sheet=sheet)
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    raise ValueError(f"Unsupported input format '{suffix}' (expected .xlsx or .csv): {path}")


def _parse_score(raw: Any, context: str, min_score: float = 1.0, max_score: float = 5.0) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ValueError(f"Missing score value at {context}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric score at {context}") from exc
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"NaN/Inf score at {context}")
    if val < min_score or val > max_score:
        raise ValueError(f"Score {val} out of allowed [{min_score}, {max_score}] range at {context}")
    return val


def _validate_dimension(raw: Any, context: str, allowed_dims: Sequence[str] = ALLOWED_DIMENSIONS) -> str:
    if raw is None or not str(raw).strip():
        raise ValueError(f"Missing dimension at {context}")
    dim = str(raw).strip()
    if dim not in allowed_dims:
        raise ValueError(f"Invalid dimension '{dim}' at {context}; expected one of {list(allowed_dims)}")
    return dim


def _anonymize_rater_key(raw: Any, context: str) -> str:
    if raw is None or not str(raw).strip():
        raise ValueError(f"Missing rater identifier at {context}")
    return str(raw).strip()


def convert_long_table(
    rows: Sequence[Dict[str, Any]],
    *,
    rater_col: str = "rater_id",
    method_col: str = "method",
    item_col: str = "item_id",
    dimension_col: str = "dimension",
    score_col: str = "score",
    reference_method: str = "Req2Inst",
    allowed_dimensions: Sequence[str] = ALLOWED_DIMENSIONS,
    min_score: float = 1.0,
    max_score: float = 5.0,
) -> Dict[str, Any]:
    """Convert allow-listed long-format ratings into human_eval_stats.py JSON schema.

    Non-allowlisted columns are ignored and never written to the output JSON.
    Original rater identifiers are replaced with deterministic anonymous labels
    (`rater_01`, `rater_02`, ...) while preserving identical rater ordering across
    all methods and dimensions.
    """
    if not rows:
        raise ValueError("Input table is empty")

    allow_cols = {rater_col, method_col, item_col, dimension_col, score_col}
    present_cols = set(rows[0].keys())
    missing_cols = sorted(allow_cols - present_cols)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    dropped_col_count = len(present_cols - allow_cols)

    # Preserve first-seen deterministic ordering while assigning anonymous IDs
    raw_to_anon: Dict[str, str] = {}
    methods_order: List[str] = []
    items_order: List[str] = []
    seen_tuples = set()
    # ratings[method][dim][anon_rater][item_id] = float
    ratings: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )

    for idx, row in enumerate(rows, start=2):
        ctx = f"row {idx}"
        raw_rater = _anonymize_rater_key(row.get(rater_col), ctx)
        if raw_rater not in raw_to_anon:
            raw_to_anon[raw_rater] = f"rater_{len(raw_to_anon) + 1:02d}"
        anon_rater = raw_to_anon[raw_rater]

        raw_method = row.get(method_col)
        if raw_method is None or not str(raw_method).strip():
            raise ValueError(f"Missing method at {ctx}")
        method = str(raw_method).strip()
        if method not in methods_order:
            methods_order.append(method)

        raw_item = row.get(item_col)
        if raw_item is None or not str(raw_item).strip():
            raise ValueError(f"Missing item_id at {ctx}")
        item_id = str(raw_item).strip()
        if item_id not in items_order:
            items_order.append(item_id)

        dim = _validate_dimension(row.get(dimension_col), ctx, allowed_dims=allowed_dimensions)
        score = _parse_score(row.get(score_col), ctx, min_score=min_score, max_score=max_score)

        key = (anon_rater, method, item_id, dim)
        if key in seen_tuples:
            raise ValueError(f"Duplicate rating entry for ({anon_rater}, {method}, {item_id}, {dim}) at {ctx}")
        seen_tuples.add(key)
        ratings[method][dim][anon_rater][item_id] = score

    anon_raters = list(raw_to_anon.values())
    if reference_method not in ratings:
        raise ValueError(f"Reference method '{reference_method}' not found in methods: {methods_order}")

    # Validate complete & consistent rater/item/dimension grids across all methods
    rater_means: Dict[str, Dict[str, List[float]]] = {}
    for method in methods_order:
        rater_means[method] = {}
        for dim in allowed_dimensions:
            if dim not in ratings[method]:
                raise ValueError(f"Method '{method}' is missing dimension '{dim}'")
            method_raters = set(ratings[method][dim].keys())
            if method_raters != set(anon_raters):
                raise ValueError(
                    f"Inconsistent rater coverage for method '{method}', dimension '{dim}': "
                    f"missing {sorted(set(anon_raters) - method_raters)}"
                )
            means_in_order: List[float] = []
            for r in anon_raters:
                item_scores = ratings[method][dim][r]
                missing_items = [it for it in items_order if it not in item_scores]
                if missing_items:
                    raise ValueError(
                        f"Missing item ratings for ({r}, {method}, {dim}): {len(missing_items)} missing"
                    )
                vals = [item_scores[it] for it in items_order]
                means_in_order.append(sum(vals) / len(vals))
            rater_means[method][dim] = means_in_order

    # Krippendorff reliability matrices for the reference method: shape (n_raters, n_items)
    krippendorff: Dict[str, List[List[float]]] = {}
    for dim in allowed_dimensions:
        krippendorff[dim] = [
            [ratings[reference_method][dim][r][it] for it in items_order]
            for r in anon_raters
        ]

    return {
        "schema_version": "1.0",
        "reference_method": reference_method,
        "dimensions": list(allowed_dimensions),
        "rater_ids": anon_raters,
        "item_ids": items_order,
        "dropped_non_allowlisted_columns": dropped_col_count,
        "krippendorff": krippendorff,
        "rater_means": rater_means,
    }


def convert_wide_workbooks(
    rater_means_rows: Sequence[Dict[str, Any]],
    mapping: Dict[str, Any],
    krippendorff_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Convert wide-format human evaluation sheets via an explicit allow-list field mapping.

    `mapping` schema:
      {
        "reference_method": "Req2Inst",
        "dimensions": ["Clarity", "Completeness", "Usability"],
        "rater_means_sheet": {
          "rater_id_column": "anonymous_rater_id",
          "method_dimension_columns": {
            "Req2Inst": {"Clarity": "req2inst_clarity", ...},
            "LoRA (Task-Specific)": {"Clarity": "lora_ts_clarity", ...}
          }
        },
        "krippendorff_sheet": {
          "rater_id_column": "anonymous_rater_id",
          "item_id_column": "item_id",
          "dimension_columns": {"Clarity": "Clarity", "Completeness": "Completeness", "Usability": "Usability"}
        }
      }
    """
    if not rater_means_rows:
        raise ValueError("rater_means sheet is empty")

    dims = list(mapping.get("dimensions", ALLOWED_DIMENSIONS))
    for d in dims:
        if d not in ALLOWED_DIMENSIONS:
            raise ValueError(f"Unsupported dimension in mapping: {d}")
    ref_method = mapping.get("reference_method", "Req2Inst")

    rm_cfg = mapping["rater_means_sheet"]
    rm_rater_col = rm_cfg["rater_id_column"]
    md_cols: Dict[str, Dict[str, str]] = rm_cfg["method_dimension_columns"]
    if ref_method not in md_cols:
        raise ValueError(f"reference_method '{ref_method}' missing from method_dimension_columns")

    allow_rm_cols = {rm_rater_col}
    for method, dim_map in md_cols.items():
        if set(dim_map.keys()) != set(dims):
            raise ValueError(f"Method '{method}' mapping must cover exact dimensions {dims}")
        allow_rm_cols.update(dim_map.values())

    present_rm_cols = set(rater_means_rows[0].keys())
    missing_rm = sorted(allow_rm_cols - present_rm_cols)
    if missing_rm:
        raise ValueError(f"rater_means sheet missing mapped columns: {missing_rm}")
    dropped_rm_cols = len(present_rm_cols - allow_rm_cols)

    raw_to_anon: Dict[str, str] = {}
    anon_raters: List[str] = []
    rater_means: Dict[str, Dict[str, List[float]]] = {
        m: {d: [] for d in dims} for m in md_cols
    }

    for idx, row in enumerate(rater_means_rows, start=2):
        ctx = f"rater_means row {idx}"
        raw_rater = _anonymize_rater_key(row.get(rm_rater_col), ctx)
        if raw_rater in raw_to_anon:
            raise ValueError(f"Duplicate rater identifier at {ctx}")
        anon = f"rater_{len(raw_to_anon) + 1:02d}"
        raw_to_anon[raw_rater] = anon
        anon_raters.append(anon)
        for method, dim_map in md_cols.items():
            for d in dims:
                col = dim_map[d]
                val = _parse_score(row.get(col), f"{ctx} [{method}/{d}]")
                rater_means[method][d].append(val)

    krippendorff: Dict[str, List[List[float]]] = {}
    item_ids: List[str] = []
    dropped_k_cols = 0

    if krippendorff_rows is not None:
        if not krippendorff_rows:
            raise ValueError("krippendorff sheet is empty")
        k_cfg = mapping["krippendorff_sheet"]
        k_rater_col = k_cfg["rater_id_column"]
        k_item_col = k_cfg["item_id_column"]
        k_dim_cols: Dict[str, str] = k_cfg["dimension_columns"]
        if set(k_dim_cols.keys()) != set(dims):
            raise ValueError(f"krippendorff_sheet dimension_columns must match {dims}")

        allow_k_cols = {k_rater_col, k_item_col} | set(k_dim_cols.values())
        present_k_cols = set(krippendorff_rows[0].keys())
        missing_k = sorted(allow_k_cols - present_k_cols)
        if missing_k:
            raise ValueError(f"krippendorff sheet missing mapped columns: {missing_k}")
        dropped_k_cols = len(present_k_cols - allow_k_cols)

        seen_pairs = set()
        grid: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
        for idx, row in enumerate(krippendorff_rows, start=2):
            ctx = f"krippendorff row {idx}"
            raw_r = _anonymize_rater_key(row.get(k_rater_col), ctx)
            if raw_r not in raw_to_anon:
                raise ValueError(f"Unknown rater in krippendorff sheet at {ctx} (must match rater_means raters)")
            anon_r = raw_to_anon[raw_r]
            raw_it = row.get(k_item_col)
            if raw_it is None or not str(raw_it).strip():
                raise ValueError(f"Missing item_id at {ctx}")
            item_id = str(raw_it).strip()
            if item_id not in item_ids:
                item_ids.append(item_id)
            if (anon_r, item_id) in seen_pairs:
                raise ValueError(f"Duplicate (rater, item_id) entry ({anon_r}, {item_id}) at {ctx}")
            seen_pairs.add((anon_r, item_id))
            for d in dims:
                grid[d][anon_r][item_id] = _parse_score(row.get(k_dim_cols[d]), f"{ctx} [{d}]")

        for d in dims:
            mat: List[List[float]] = []
            for r in anon_raters:
                missing_items = [it for it in item_ids if it not in grid[d][r]]
                if missing_items:
                    raise ValueError(f"Missing krippendorff ratings for ({r}, {d}): {len(missing_items)} missing")
                mat.append([grid[d][r][it] for it in item_ids])
            krippendorff[d] = mat

    return {
        "schema_version": "1.0",
        "reference_method": ref_method,
        "dimensions": dims,
        "rater_ids": anon_raters,
        "item_ids": item_ids,
        "dropped_non_allowlisted_columns": {
            "rater_means_sheet": dropped_rm_cols,
            "krippendorff_sheet": dropped_k_cols,
        },
        "krippendorff": krippendorff,
        "rater_means": rater_means,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_long = sub.add_parser("long", help="Convert a single long-format .xlsx/.csv file")
    p_long.add_argument("--input", type=Path, required=True)
    p_long.add_argument("--sheet", default=None, help="Worksheet name (for .xlsx)")
    p_long.add_argument("--rater-col", default="rater_id")
    p_long.add_argument("--method-col", default="method")
    p_long.add_argument("--item-col", default="item_id")
    p_long.add_argument("--dimension-col", default="dimension")
    p_long.add_argument("--score-col", default="score")
    p_long.add_argument("--reference-method", default="Req2Inst")
    p_long.add_argument("--output-json", type=Path, required=True)

    p_wide = sub.add_parser("wide", help="Convert wide-format .xlsx/.csv workbook(s) via a JSON field mapping")
    p_wide.add_argument("--rater-means", type=Path, required=True)
    p_wide.add_argument("--rater-means-sheet", default=None)
    p_wide.add_argument("--krippendorff", type=Path, default=None)
    p_wide.add_argument("--krippendorff-sheet", default=None)
    p_wide.add_argument("--mapping-json", type=Path, required=True)
    p_wide.add_argument("--output-json", type=Path, required=True)

    args = parser.parse_args()
    if args.mode == "long":
        rows = read_table_rows(args.input, sheet=args.sheet)
        payload = convert_long_table(
            rows,
            rater_col=args.rater_col,
            method_col=args.method_col,
            item_col=args.item_col,
            dimension_col=args.dimension_col,
            score_col=args.score_col,
            reference_method=args.reference_method,
        )
    else:
        mapping = json.loads(args.mapping_json.read_text(encoding="utf-8"))
        rm_rows = read_table_rows(args.rater_means, sheet=args.rater_means_sheet)
        k_rows = read_table_rows(args.krippendorff, sheet=args.krippendorff_sheet) if args.krippendorff else None
        payload = convert_wide_workbooks(rm_rows, mapping, krippendorff_rows=k_rows)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Wrote anonymized JSON to {args.output_json} "
        f"(raters={len(payload['rater_ids'])}, methods={len(payload['rater_means'])}, "
        f"items={len(payload['item_ids'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
