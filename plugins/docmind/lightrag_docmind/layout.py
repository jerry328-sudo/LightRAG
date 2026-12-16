"""Map structured DocMind layouts to the V1 MinerU bundle LightRAG consumes."""
import json
import math
import re
import subprocess
from collections import defaultdict
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from .client import check_cancelled, field
from .table_source import record_source_crop

FIGURES = {"figure", "image", "picture", "chart"}
LABELS = {"figure_name", "figure_note", "table_name", "table_note"}
IGNORED = {"head", "foot", "head_pagenum", "foot_pagenum", "head_image", "foot_image"}
TABLE_LABEL = re.compile(r"^\s*(?:table\b|tab\.|表\s*[\d一二三四五六七八九十])", re.I)
NUMBERED_FIGURE = re.compile(
    r"^\s*(?:fig\.?|figure)\s+\d+(?:[.-]\d+)*[.:]?\s+([A-Z]\w*)\b",
    re.I,
)
PANEL_LABEL = re.compile(r"^\s*\(?([a-h])\)?[.):]?(?=\s)")
PROSE_FIGURE_VERBS = {
    "also", "can", "compares", "contains", "demonstrates", "describes", "displays",
    "gives", "highlights", "illustrates", "indicates", "is", "may", "presents",
    "provides", "reveals", "shows", "summarizes", "will",
}
FIG_LABEL = re.compile(r"^\s*(?:figure\b|fig\.?\s*(?=\d)|图\s*[\d一二三四五六七八九十])", re.I)


_NUMBER_ONLY = re.compile(r"^\s*(figure|fig\.?|table|tab\.|图|表)\s*(\d+)[.:]?\s*$", re.I)
_DOI_NOTE = re.compile(r"^\s*doi:\s*\S+\.([gt])\d+\s*$", re.I)


def fold_caption_runs(page):
    """Pair a numbered label with the immediately following typed prose."""
    joined, consumed, paired = {}, set(), set()
    for left, right in zip(page, page[1:]):
        if left[2] not in LABELS or right[2] != left[2] or not _NUMBER_ONLY.fullmatch(left[3]):
            continue
        a, b = left[-1], right[-1]
        body = right[3].strip()
        if (
            not a or not b or not body or TABLE_LABEL.match(body) or FIG_LABEL.match(body)
            or _DOI_NOTE.match(body) or abs(a[0] - b[0]) > 25
            or not -4 <= b[1] - a[3] <= 15
        ):
            continue
        match = _NUMBER_ONLY.fullmatch(left[3])
        typ = "table" if match[1].casefold().startswith(("tab", "表")) else "figure"
        joined[left[1]] = (
            *left[:2], typ + "_name", left[3] + " " + body, "",
            union([left[5], right[5]]), union([a, b]),
        )
        paired.add(left[1])
        consumed.add(right[1])
    return joined, consumed, paired


def source_numbered_captions(pdf, pg):
    """Read original PDF text below a standalone uppercase FIGURE heading."""
    try:
        raw = subprocess.run(
            ["pdftotext", "-f", str(pg + 1), "-l", str(pg + 1), "-cropbox",
             "-bbox-layout", str(pdf), "-"], check=True, timeout=8, capture_output=True,
        ).stdout
        if len(raw) > 2_000_000:
            return []
        page = ElementTree.fromstring(raw).find(".//{*}page")
        if page is None:
            return []
        w, h = float(page.get("width")), float(page.get("height"))
        layout = []
        for line in page.findall(".//{*}line"):
            words = " ".join(word.text or "" for word in line.findall("{*}word")).strip()
            box = normalize([float(line.get(key)) for key in ("xMin", "yMin", "xMax", "yMax")], (w, h))
            if words:
                layout.append((words, box))
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError, StopIteration, ValueError, TypeError):
        return []
    captions = []
    for heading, a in layout:
        if not re.fullmatch(r"FIGURE\s+\d+", heading):
            continue
        candidates = sorted((b[1], body, b) for body, b in layout if (
            -3 <= b[1] - a[3] <= 20 and abs(a[0] - b[0]) <= 10
            and len(body) >= 12 and not _NUMBER_ONLY.fullmatch(body)
        ))
        if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
            continue
        _, body, b = candidates.pop(0)
        joined = heading + " " + body
        # Wrap only across a same-column, line-height continuation.
        if not body.endswith((".", "!", "?")):
            more = [row for row in candidates if -2 <= row[2][1] - b[3] <= 11]
            if len(more) != 1 or not more[0][1].endswith((".", "!", "?")):
                continue
            joined += " " + more[0][1]
            b = more[0][2]
        captions.append((joined, union([a, b])))
    return captions


def pixels(row):
    pos = field(row, "pos") or []
    points = [(field(p, "x"), field(p, "y")) for p in pos if isinstance(p, dict)]
    if len(points) < 2 or not all(
        type(n) in (int, float) and math.isfinite(n) for p in points for n in p
    ):
        return None
    xs, ys = zip(*points)
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize(box, size):
    if box is None or not size:
        return None
    w, h = size
    bounds = [w,h,w,h]
    return [int(round(max(0, min(v, b)) * 1000 / b)) for v,b in zip(box,bounds)]


def table_grid(text):
    rows = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = re.split(r"(?<!\\)\|", line.strip())[1:]
        if cells and not cells[-1].strip():
            cells.pop()
        cells = [c.strip().replace(r"\|", "|") for c in cells]
        if cells and not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            rows.append(cells)
    if not rows or not any(any(row) for row in rows):
        return []
    return rows



def structured_table(row):
    """Use inclusive grid bounds only when the provider explicitly gives spans."""
    cells = field(row, "cells")
    nr, nc = field(row, "numRow"), field(row, "numCol")
    if (
        not isinstance(cells, list) or not cells
        or type(nr) is not int or type(nc) is not int
        or not 0 < nr * nc <= 100_000 or nr < 1 or nc < 1
    ):
        return None
    starts = defaultdict(list)
    covered = set()
    spanned = has_text = False
    for c in cells:
        x0, x1, y0, y1 = (field(c, k) for k in ("xsc", "xec", "ysc", "yec"))
        if not all(type(n) is int for n in (x0, x1, y0, y1)):
            return None
        if not (0 <= x0 <= x1 < nc and 0 <= y0 <= y1 < nr):
            return None
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if (x, y) in covered:
                    return None
                covered.add((x, y))
        rs, cs = y1 - y0 + 1, x1 - x0 + 1
        spanned |= rs > 1 or cs > 1
        children = field(c, "layouts") or []
        text = str(field(c, "text") or "").strip() or "\n".join(
            str(field(child, "text") or "").strip()
            for child in children if isinstance(child, dict)
        ).strip()
        has_text |= bool(text)
        starts[y0].append((x0, rs, cs, text))
    if not spanned or not has_text or len(covered) != nr * nc:
        return None
    html = ["<table>"]
    for y in range(nr):
        html.append("<tr>")
        for _, rs, cs, text in sorted(starts[y]):
            attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            html.append(f"<td{attrs}>{escape(text)}</td>")
        html.append("</tr>")
    html.append("</table>")
    return "".join(html), nr, nc


def union(rects):
    return [
        min(r[0] for r in rects), min(r[1] for r in rects),
        max(r[2] for r in rects), max(r[3] for r in rects),
    ]


def panel_neighbor(a, b, minimum_overlap=.6):
    x_overlap = min(a[2], b[2]) - max(a[0], b[0])
    y_overlap = min(a[3], b[3]) - max(a[1], b[1])
    return (
        -40 <= x_overlap <= 12
        and y_overlap >= minimum_overlap * min(a[3] - a[1], b[3] - b[1])
    ) or (
        -40 <= y_overlap <= 12
        and x_overlap >= minimum_overlap * min(a[2] - a[0], b[2] - b[0])
    )


def grouped_panels(page, caption, nearest, paired=False):
    """Merge a contiguous, connected run only with positive panel-label evidence."""
    cap = caption[-1]
    if not NUMBERED_FIGURE.match(caption[3]) or cap is None:
        return []
    panels = []
    for row in reversed(page):
        if row[1] >= caption[1] or row[2] in IGNORED:
            continue
        box = row[-1]
        if row[2] not in FIGURES or box is None or box[3] > cap[1] + 5:
            break
        overlap = min(cap[2], box[2]) - max(cap[0], box[0])
        if not paired and overlap < .65 * (box[2] - box[0]):
            break
        if panels and not any(panel_neighbor(box, existing[-1], .35 if paired else .6) for existing in panels):
            break
        panels.append(row)
    if not 2 <= len(panels) <= 6 or (nearest is not None and nearest not in {r[1] for r in panels}):
        return []
    panel_ids = {m[1] for r in panels if (m := PANEL_LABEL.match(r[3]))}
    # Delimit lettered panel descriptions (e.g., ". a …, b …"), not prose a's.
    caption_ids = set(re.findall(r"[.;,)]\s*\(?([a-h])\)?\s+(?=[A-Z])", caption[3]))
    # Printed panel tags can be nested in a chart label or read as a table cell.
    fig = re.match(r"(?i)^\s*(?:fig\.?|figure)\s+(\d+)", caption[3])
    if fig:
        number = fig[1]
        panel_ids.update(
            letter for row in panels
            for letter in re.findall(r"(?im)^\s*(?:[>#|]+\s*)?" + number + r"([a-h])(?=\s|$)", row[3])
        )
    extent = union([row[-1] for row in panels])
    if paired and not (
        extent[3] <= cap[1] + 5 and 0 <= cap[1] - extent[3] <= 45
        and extent[0] - 65 <= cap[0] <= extent[0] + .35 * (extent[2] - extent[0])
        and min(extent[2], cap[2]) > max(extent[0], cap[0])
    ):
        return []
    caption_ids.update(re.findall(r"\(([a-h])\)\s+", caption[3]))
    if len(panel_ids & caption_ids) < 2 and not paired:
        return []
    return list(reversed(panels))


def cross_page_caption(row, page, previous, metadata, attached):
    """A full-width edge label can describe the previous page's terminal figure."""
    _, _, kind, text, _, _, box = row
    m = NUMBERED_FIGURE.match(text)
    if (
        kind not in {"text", "figure_name"} or m is None
        or not m[1][0].isupper() or m[1].lower() in PROSE_FIGURE_VERBS
        or box is None or box[2] - box[0] < 600
    ):
        return None
    first, last = page[0], page[-1]
    if not ((row == last and box[1] >= 700) or (row == first and box[1] <= 140)):
        return None
    if any(r[2] in FIGURES for r in page):
        return None
    hit = previous[-1] if previous else None
    if hit is None or hit[2] not in FIGURES or hit[-1] is None:
        return None
    if (hit[0], hit[1]) in attached or (metadata.get((hit[0], hit[1])) or [[], []])[0]:
        return None
    hbox = hit[-1]
    overlap = min(hbox[2], box[2]) - max(hbox[0], box[0])
    if hbox[3] < 875 or hbox[2] - hbox[0] < 600 or overlap < .7 * (hbox[2] - hbox[0]):
        return None
    # Two independent panel descriptions distinguish long captions from an
    # otherwise plausible sentence starting "Fig. 3".
    if len(set(re.findall(r"[.;,)]\s*\(?([a-h])\)?\s+(?=[A-Z])", text))) < 2:
        return None
    return hit

def crop_pdf(pdf, output, page, size, box):
    w,h = size
    if w*h > 25_000_000:
        raise ValueError("DocMind supplied oversized rendering dimensions")
    x0 = max(0, math.floor(box[0]))
    y0 = max(0, math.floor(box[1]))
    x1 = min(w, math.ceil(box[2]))
    y1 = min(h, math.ceil(box[3]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("DocMind supplied an empty figure box")
    subprocess.run(
        ["pdftoppm","-f",str(page+1),"-l",str(page+1),"-cropbox",
         "-scale-to-x",str(w),"-scale-to-y",str(h),
         "-x",str(x0),"-y",str(y0),"-W",str(x1-x0),"-H",str(y1-y0),
         "-png","-singlefile",str(pdf),str(output.with_suffix(""))],
        check=True, timeout=40, capture_output=True,
    )
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError("Could not render the original PDF image")


def assoc_score(a, b):
    if a is None or b is None:
        return None
    overlap = max(0, min(a[2],b[2])-max(a[0],b[0]))
    if overlap < .35 * max(1, min(a[2]-a[0],b[2]-b[0])):
        return None
    gap = max(0, a[1]-b[3], b[1]-a[3])
    return gap if gap <= 70 else None


def make_bundle(layouts, sizes, pdf: Path, raw: Path, event=None):
    raw.mkdir(parents=True, exist_ok=True)
    (raw/"images").mkdir(exist_ok=True)
    rows, hits, labels = [], defaultdict(list), defaultdict(list)
    pages, tables = defaultdict(list), {}
    used = set()
    warnings = defaultdict(int)
    for x in layouts:
        pg, index = field(x,"pageNum"), field(x,"index")
        if type(pg) is not int or type(index) is not int or min(pg,index) < 0:
            raise ValueError("Invalid DocMind page or reading-order index")
        if (pg,index) in used:
            raise ValueError("Duplicate DocMind page/index")
        used.add((pg,index))
        kind = str(field(x,"type","")).lower()
        text = str(field(x,"text") or "").strip()
        md = str(field(x,"markdownContent") or "").strip()
        rect = pixels(x)
        row = (pg,index,kind,text,md,rect,normalize(rect,sizes.get(pg)))
        rows.append(row)
        if kind not in IGNORED and (text or md or kind in FIGURES or kind == "table"):
            pages[pg].append(row)
        if kind == "table":
            tables[(pg, index)] = x
        # Tiny first-page decorations with no numbered caption are not scientific
        # figures; preserve the source PDF rather than index their generated prose.
        if pg == 0 and kind in FIGURES and row[-1] and not FIG_LABEL.match(text) and (
            row[-1][2] - row[-1][0] <= 25 and row[-1][3] - row[-1][1] <= 25
        ):
            rows.pop()
            pages[pg].pop()
            warnings["tiny_unlabeled_first_page_graphic"] += 1
        elif kind in FIGURES or kind == "table":
            hits[pg].append(row)
        elif kind in LABELS and text:
            labels[pg].append(row)
    for page in pages.values():
        page.sort(key=lambda row: row[1])
    metadata = defaultdict(lambda: [[],[]])
    attached = set()
    merged = {}
    panel_owner = {}
    caption_positions = {}
    for pg, page_labels in labels.items():
        joins, consumed, paired = fold_caption_runs(pages[pg])
        attached.update((pg, ix) for ix in consumed)
        for row in sorted(page_labels):
            if row[1] in consumed:
                continue
            row = joins.get(row[1], row)
            _,ix,kind,text,_,_,box = row
            is_note = kind.endswith("_note")
            doi = _DOI_NOTE.match(text)
            implied = (
                "table" if TABLE_LABEL.match(text) else "figure" if FIG_LABEL.match(text)
                else ("table" if doi[1].lower() == "t" else "figure") if doi
                else "table" if kind.startswith("table") else None
            )
            if FIG_LABEL.match(text) or TABLE_LABEL.match(text):
                is_note = False
            distances = []
            for hit in hits[pg]:
                _,jx,hkind,_,_,_,hbox = hit
                typ = "table" if hkind == "table" else "figure"
                if implied and implied != typ:
                    continue
                dist = assoc_score(box, hbox)
                if dist is not None:
                    distances.append((dist,panel_owner.get((pg,jx), jx)))
            best = {}
            for distance, index in distances:
                best[index] = min(distance, best.get(index, distance))
            distances = sorted((distance, index) for index, distance in best.items())
            nearest = distances[0][1] if distances and (
                len(distances) == 1 or distances[1][0] - distances[0][0] >= 8
            ) else None
            group = (
                grouped_panels(pages[pg], row, nearest, paired=ix in paired)
                if not is_note and implied == "figure" else []
            )
            if nearest is not None or group:
                if group and not any(
                    (pg, r[1]) in attached or metadata.get((pg, r[1])) for r in group
                ):
                    first = group[0]
                    rect = union([r[5] for r in group])
                    merged[(pg, first[1])] = (
                        pg, first[1], first[2], "\n\n".join(r[3] for r in group if r[3]),
                        "", rect, normalize(rect, sizes.get(pg)),
                    )
                    attached.update((pg, r[1]) for r in group[1:])
                    panel_owner.update({(pg, r[1]): first[1] for r in group[1:]})
                    nearest = first[1]
                if nearest is None:
                    warnings["unmatched_caption_or_note"] += 1
                    continue
                metadata[(pg,nearest)][int(is_note)].append(text)
                attached.add((pg,ix))
            else:
                warnings["unmatched_caption_or_note"] += 1
    for pg, page in pages.items():
        for row in (page[:1] + page[-1:] if len(page) > 1 else page):
            if (pg, row[1]) in attached:
                continue
            hit = cross_page_caption(row, page, pages.get(pg - 1), metadata, attached)
            if hit:
                metadata[(hit[0],hit[1])][0].append(row[3])
                if row[2] in LABELS:
                    warnings["unmatched_caption_or_note"] -= 1
                caption_positions[hit[:2]] = {"page_idx":pg,"bbox":row[-1]}
                attached.add(row[:2])
    if pdf.is_file():
        for pg, page_hits in hits.items():
            figures = [
                r for r in page_hits if r[2] in FIGURES and r[-1] is not None and r[:2] not in attached
            ]
            if not any(not metadata[r[:2]][0] for r in figures):
                continue
            known = {
                key.group(1) for r in figures for cap in metadata[r[:2]][0]
                if (key := re.match(r"(?i)^\s*fig(?:ure)?\.?\s*(\d+)\b", cap))
            }
            for caption, box in source_numbered_captions(pdf, pg):
                number = re.match(r"FIGURE (\d+)", caption)[1]
                if number in known:
                    continue
                candidates = []
                for hit in figures:
                    geom = merged.get(hit[:2], hit)[-1]
                    if (
                        box[1] < geom[3] - max(8, .18 * (geom[3] - geom[1]))
                        or metadata[hit[:2]][0]
                    ):
                        continue
                    dist = assoc_score(box, geom)
                    if dist is not None:
                        candidates.append((dist, hit[1]))
                candidates.sort()
                if candidates and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] >= 8):
                    key = (pg, candidates[0][1])
                    metadata[key][0].append(caption)
                    caption_positions[key] = {"page_idx": pg, "bbox": box}
                    known.add(number)
    out = []
    for row in sorted(rows):
        pg,ix,kind,text,md,rect,box = merged.get(row[:2], row)
        check_cancelled(event)
        if kind in IGNORED or (pg,ix) in attached:
            continue
        item = {"page_idx":pg}
        if box is not None:
            item["bbox"] = box
        caps, notes = metadata[(pg,ix)]
        if kind in FIGURES:
            if rect is None or pg not in sizes:
                raise ValueError("DocMind figure has no verified page crop coordinates")
            name = f"images/p{pg+1:05d}-{ix:07d}.png"
            crop_pdf(pdf, raw/name, pg, sizes[pg], rect)
            if caps and re.match(r"(?im)^\s*#+\s*(?:fig(?:ure)?\.?|图)\s*\d+\s*$", text.split("\n", 1)[0]):
                parts = re.split(r"\n\s*\n", text, maxsplit=2)
                text = parts[2] if len(parts) == 3 else ""
            # Figure payloads can contain synthesized chart readings rather
            # than OCR of printed text. Do not index them as source content.
            item.update(type="image",img_path=name,image_caption=caps,
                        caption="\n".join(caps),image_footnote=notes)
            if location := caption_positions.get((pg, ix)):
                item["docmind_caption_position"] = location
        elif kind == "table":
            grid = table_grid(text) or table_grid(md)
            rich = structured_table(tables[(pg, ix)])
            if rich:
                html, nr, nc = rich
                item.update(type="table",table_body=html,num_rows=nr,num_cols=nc,
                            table_caption=caps,caption="\n".join(caps),table_footnote=notes)
            elif grid:
                item.update(type="table",table_body=grid,table_caption=caps,
                            caption="\n".join(caps),table_footnote=notes)
                warnings["table_cell_spans_not_supplied"] += 1
                if not record_source_crop(item, pdf, raw, pg, ix, sizes.get(pg), rect, crop_pdf):
                    warnings["table_source_crop_unavailable"] += 1
            else:
                if rect is None or pg not in sizes:
                    raise ValueError("DocMind table returned neither a grid nor a crop")
                name = f"images/p{pg+1:05d}-{ix:07d}-table.png"
                crop_pdf(pdf, raw/name, pg, sizes[pg], rect)
                item.update(type="image",img_path=name,image_caption=caps,
                            caption="\n".join(caps),image_footnote=notes,text=text)
                warnings["table_retained_as_image"] += 1
        elif kind == "formula":
            expr = text or md
            if not expr:
                continue
            is_inline = expr.startswith("$") and expr.endswith("$") and not expr.startswith("$$")
            if is_inline:
                item.update(type="text",text=expr)
            else:
                item.update(type="equation",text=expr,text_format="block")
        elif kind in {"title","contents_title"}:
            if not text:
                continue
            marker = re.match(r"^(#{1,6})\s", md)
            number = re.match(r"^(\d+(?:\.\d+)*)\.?\s", text)
            level = min(6,len(number[1].split("."))+1) if number else (
                len(marker[1]) if marker else 1
            )
            item.update(type="text",text=text,text_level=level)
        else:
            if not text and not md:
                continue
            # Prefer Markdown for text so inline mathematical markup survives.
            # Remote image URLs are never part of the persisted block text.
            content = text if kind in LABELS or re.search(r"!\[[^\]]*\]\(",md) else md or text
            item.update(type="text",text=content)
        out.append(item)
    if not out:
        raise ValueError("DocMind returned no usable content")
    (raw/"content_list.json").write_text(json.dumps(out,ensure_ascii=False),encoding="utf-8")
    actual_warnings = {k: v for k, v in warnings.items() if v}
    (raw/"warnings.json").write_text(json.dumps(actual_warnings),encoding="utf-8")
    return out,actual_warnings
