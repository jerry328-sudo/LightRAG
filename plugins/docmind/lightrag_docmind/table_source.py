"""Visual source evidence for flattened DocMind tables."""
from pathlib import Path
import re
from subprocess import SubprocessError

from lightrag.sidecar.ir import AssetSpec

SOURCE_KEY = "docmind_source_crop"
_SOURCE_REF = re.compile(r"images/docmind-table-source-p\d{5,}-\d{7,}\.png\Z")


def record_source_crop(item, pdf, bundle, pg, ix, size, rect, crop_pdf):
    """Keep the original table image out of the searchable table body."""
    if size is None or rect is None:
        return False
    ref = f"images/docmind-table-source-p{pg+1:05d}-{ix:07d}.png"
    path = bundle / ref
    try:
        crop_pdf(pdf, path, pg, size, rect)
    except (OSError, SubprocessError, ValueError):
        # The layout caller emits an explicit warning; failure to render
        # optional visual evidence must not drop the readable table.
        path.unlink(missing_ok=True)
        return False
    item[SOURCE_KEY] = ref
    return True


def attach_source_crops(ir, items, bundle: Path):
    """Link one asset per table in passthrough extras, with no drawing block."""
    by_ref = {}
    for index, item in enumerate(items):
        if SOURCE_KEY not in item:
            continue
        ref = item[SOURCE_KEY]
        if (
            item.get("type") != "table"
            or not isinstance(ref, str)
            or not _SOURCE_REF.fullmatch(ref)
        ):
            raise ValueError("Invalid DocMind table source-crop reference")
        asset = bundle / ref
        if not asset.resolve().is_relative_to(bundle.resolve()) or not asset.is_file():
            raise ValueError("Missing or unsafe DocMind table source crop")
        by_ref[f"content_list.json#/{index}"] = (ref, asset)
    if not by_ref:
        return

    stem = Path(ir.document_name).stem or ir.document_name
    used_refs = {asset.ref for asset in ir.assets}
    used_names = {asset.suggested_name for asset in ir.assets}
    for block in ir.blocks:
        for table in block.tables:
            pair = by_ref.pop(table.self_ref, None)
            if pair is None:
                continue
            ref, asset = pair
            if ref in used_refs or asset.name in used_names:
                raise ValueError("Duplicate DocMind table source crop")
            used_refs.add(ref)
            used_names.add(asset.name)
            ir.assets.append(AssetSpec(ref=ref, suggested_name=asset.name, source=asset))
            table.extras[SOURCE_KEY] = {
                "path": f"{stem}.blocks.assets/{asset.name}",
                "format": "png",
                "origin": "original_pdf_crop",
            }
    if by_ref:
        raise ValueError("DocMind table source crop has no native table")
