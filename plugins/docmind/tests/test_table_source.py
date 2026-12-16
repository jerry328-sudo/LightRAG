import json
import shutil
import tempfile
import unittest
from pathlib import Path
from subprocess import CalledProcessError

from lightrag.parser.external.mineru.ir_builder import MinerUIRBuilder
from lightrag.sidecar import write_sidecar
from lightrag_docmind.layout import crop_pdf
from lightrag_docmind.table_source import SOURCE_KEY, attach_source_crops, record_source_crop

FIXTURE = Path(__file__).parent / "fixtures" / "layout.pdf"


class TableSourceTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler required")
    def test_native_table_keeps_original_crop_without_extra_block(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            bundle = root / "bundle"
            (bundle / "images").mkdir(parents=True)
            cells = [["Group", "Test", "Capacity [Ah]"], ["Flooded", "Cold", "72.6"]]
            item = dict(type="table", page_idx=0, bbox=[100, 100, 800, 350],
                        table_body=cells, caption="Table 1. Test limits.",
                        table_footnote=["Sample conditioned at 25 C."])
            self.assertTrue(
                record_source_crop(item, FIXTURE, bundle, 0, 4, (500, 600),
                                   [50, 60, 400, 210], crop_pdf)
            )
            (bundle / "content_list.json").write_text(json.dumps([item]))
            ir = MinerUIRBuilder().normalize_from_workdir(bundle, document_name="case.pdf")
            attach_source_crops(ir, [item], bundle)
            out = root / "case.parsed"
            result = write_sidecar(ir, parsed_dir=out, doc_id="doc-" + "a" * 32, engine="docmind")
            self.assertEqual(result["content"].count("<table "), 1)
            self.assertNotIn("<drawing", result["content"])
            self.assertFalse((out / "case.drawings.json").exists())
            tables = json.loads((out / "case.tables.json").read_text())["tables"]
            self.assertEqual(len(tables), 1)
            table, = tables.values()
            self.assertEqual(json.loads(table["content"]), cells)
            self.assertEqual(table["footnotes"], ["Sample conditioned at 25 C."])
            crop = table["extras"][SOURCE_KEY]
            self.assertEqual(crop["origin"], "original_pdf_crop")
            self.assertEqual(crop["path"], "case.blocks.assets/docmind-table-source-p00001-0000004.png")
            self.assertEqual((out / crop["path"]).read_bytes(), (bundle/item[SOURCE_KEY]).read_bytes())

    def test_missing_crop_keeps_readable_grid(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "images").mkdir()
            calls = []

            def broken_render(_pdf, output, _page, _size, _rect):
                calls.append(output)
                output.write_bytes(b"partial")
                raise CalledProcessError(1, "pdftoppm")

            item = {"type":"table", "table_body":[["Lab", "96.4"]]}
            self.assertFalse(record_source_crop(item, FIXTURE, root, 0, 3, (500,600),
                                                [10,20,100,150], broken_render))
            self.assertEqual(len(calls), 1)
            self.assertFalse(calls[0].exists())
            self.assertNotIn(SOURCE_KEY, item)
            self.assertEqual(item["table_body"], [["Lab", "96.4"]])
