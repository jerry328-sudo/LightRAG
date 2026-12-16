import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from lightrag.parser.base import ResolvedSource
from lightrag_docmind.client import DocMindClient, PAGE_BATCH, page_sizes
from lightrag_docmind.layout import make_bundle, table_grid
from lightrag_docmind.parser import DocMindParser, _local_read, signature

FIXTURE = Path(__file__).parent/"fixtures"
DOC_ID = "doc-"+"a"*32


def fixture():
    rows = json.loads((FIXTURE/"layouts.json").read_text())
    status = json.loads((FIXTURE/"status.json").read_text())
    return rows,page_sizes(status)


def layout_row(page,index,kind,text,box):
    x0,y0,x1,y1 = box
    return dict(pageNum=page,index=index,type=kind,text=text,
                pos=[dict(x=x0,y=y0),dict(x=x1,y=y1)])


class LayoutTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler required")
    def test_captured_basic_response(self):
        rows,sizes = fixture()
        figure = next(r for r in rows if r["type"] == "figure")
        figure["text"] = "| Inferred sample | 58.625 |"
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            items,warnings=make_bundle(rows,sizes,FIXTURE/"layout.pdf",root)
            fig=next(i for i in items if i["type"]=="image")
            self.assertIn("Simulated discharge voltage",fig["caption"])
            self.assertIn("generated",fig["image_footnote"][0])
            self.assertTrue((root/fig["img_path"]).is_file())
            self.assertTrue(all(0<=x<=1000 for x in fig["bbox"]))
            table=next(i for i in items if i["type"]=="table")
            self.assertIn("Synthetic calibration",table["caption"])
            self.assertEqual(table["table_body"][-1],["B","1.92","1.45"])
            self.assertEqual(warnings,{"table_cell_spans_not_supplied":1})
            self.assertNotIn("example.invalid",(root/"content_list.json").read_text())
            ir=_local_read(root,"layout.pdf")
            self.assertEqual({p.anchor for b in ir.blocks for p in b.positions},{"1","2"})
            self.assertEqual(sum(len(b.drawings) for b in ir.blocks),1)
            self.assertNotIn("58.625","\n".join(b.content_template for b in ir.blocks))
            self.assertEqual(figure["text"],"| Inferred sample | 58.625 |")
            self.assertEqual(sum(len(b.tables) for b in ir.blocks),1)
            self.assertIn(r"\int",next(e.latex for b in ir.blocks for e in b.equations))

    def test_ambiguous_caption_stays_searchable(self):
        rows=[]
        for i,k in enumerate(("table","table","figure_name")):
            rows.append(dict(pageNum=0,index=i,type=k,
              text="Table 1. Ambiguous caption" if i==2 else "| x |",
              pos=[dict(x=10,y=10),dict(x=100,y=40)]))
        with tempfile.TemporaryDirectory() as path:
            items,warnings=make_bundle(rows,{0:(200,200)},FIXTURE/"layout.pdf",Path(path))
            self.assertTrue(all(not i["caption"] for i in items if i["type"]=="table"))
            self.assertTrue(any(i.get("text","").startswith("Table 1") for i in items))
            self.assertEqual(warnings["unmatched_caption_or_note"],1)

    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler required")
    def test_composite_crop_caption(self):
        rows = [
            layout_row(0, 2, "figure", "a Map", (100, 65, 495, 273)),
            layout_row(0, 3, "figure", "b Range", (513, 65, 897, 289)),
            layout_row(0, 4, "figure", "Temperature", (100, 295, 897, 456)),
            layout_row(0, 5, "figure_name", "Fig. 1 Operating conditions. a Map. b Range. c Temperature.",
                       (68, 463, 930, 530)),
            layout_row(0, 6, "figure_note", "Note on panel c", (710, 521, 890, 533)),
        ]
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            items, warnings = make_bundle(rows,{0:(1000,1000)},FIXTURE/"layout.pdf",root)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["bbox"], [100, 65, 897, 456])
            self.assertNotIn("text", items[0])
            self.assertTrue(items[0]["caption"].startswith("Fig. 1"))
            self.assertEqual(items[0]["image_footnote"], ["Note on panel c"])
            self.assertTrue((root/items[0]["img_path"]).is_file())
            self.assertFalse(warnings)

    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler required")
    def test_cross_page_caption_not_prose(self):
        caption = "Fig. 3 Energy consumption. a Local range. b Highway range."
        prose = "Fig. 3 shows the results. a Local range. b Highway range."
        rows = [
            layout_row(0, 2, "figure", "a Local range", (85, 220, 915, 945)),
            layout_row(1, 2, "text", "Discussion continues.", (69, 63, 495, 360)),
        ]
        for text, expected in ((caption, caption), (prose, "")):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as path:
                root = Path(path)
                edge = layout_row(1, 3, "text", text, (69, 790, 930, 945))
                items, warnings = make_bundle(
                    rows + [edge],{0:(1000,1000),1:(1000,1000)},FIXTURE/"layout.pdf",root
                )
                self.assertEqual(items[0]["caption"], expected)
                self.assertEqual(items[0]["page_idx"], 0)
                ir = _local_read(root,"layout.pdf")
                block = next(b for b in ir.blocks if b.drawings)
                position = ("2", [69., 790., 930., 945.])
                actual = {(p.anchor, tuple(p.range)) for p in block.positions}
                if expected:
                    self.assertEqual(items[0]["docmind_caption_position"], {"page_idx":1,"bbox":[69,790,930,945]})
                    self.assertNotIn(text,[i.get("text") for i in items])
                    self.assertIn((position[0], tuple(position[1])),actual)
                else:
                    self.assertNotIn("docmind_caption_position",items[0])
                    self.assertEqual(items[-1]["text"],text)
                self.assertFalse(warnings)

    def test_explicit_cell_spans_survive_mineru_bridge(self):
        table = next(row for row in fixture()[0] if row["type"] == "table")
        grid = table_grid(table["text"])
        table.update(numRow=len(grid),numCol=len(grid[0]))
        cells = [
            dict(xsc=x,xec=x,ysc=y,yec=y,layouts=[dict(text=text)])
            for y,row in enumerate(grid) for x,text in enumerate(row)
        ]
        # The provider can emit explicit inclusive bounds. The frozen sample
        # instead repeats the heading as separate cells; never guess spans.
        cells[0]["yec"] = 1
        cells[1]["xec"] = 2
        cells[0]["layouts"][0]["text"] = "Sample <A>"
        table["cells"] = [cell for i,cell in enumerate(cells) if i not in {2,3}]
        for overlap in (False, True):
            with self.subTest(overlap=overlap), tempfile.TemporaryDirectory() as path:
                root = Path(path)
                if overlap:
                    table["cells"].append(cells[2])
                items, warnings = make_bundle([table],{1:(1000,1000)},FIXTURE/"layout.pdf",root)
                body = items[0]["table_body"]
                if overlap:
                    self.assertIsInstance(body, list)
                    self.assertEqual(warnings, {"table_cell_spans_not_supplied":1})
                else:
                    self.assertIn('<td rowspan="2">Sample &lt;A&gt;</td>',body)
                    self.assertIn('<td colspan="2">Measured quantities</td>',body)
                    native = next(t for b in _local_read(root,"layout.pdf").blocks for t in b.tables)
                    self.assertIn('colspan="2"',native.html)
                    self.assertEqual((native.num_rows,native.num_cols),(4,3))
                    self.assertFalse(warnings)

    def test_grid_escaped_pipe(self):
        self.assertEqual(table_grid(r"| A\|B | C |"+"\n| --- | --- |"),[["A|B","C"]])


class ClientTest(unittest.TestCase):
    def test_resume_existing_paid_task_and_paginate(self):
        client=object.__new__(DocMindClient)
        client.submit=lambda _: self.fail("must not resubmit")
        client.status=lambda _: {"Status":"success"}
        offsets=[]
        def page(job,n):
            self.assertEqual(job,"test")
            offsets.append(n)
            return [{"pageNum":0,"index":i} for i in range(n,n+(PAGE_BATCH if n==0 else 1))]
        client.layouts=page
        with tempfile.TemporaryDirectory() as path:
            journal=Path(path)/"job.json"
            journal.write_text('{"stage":"submitted","job":"test"}')
            rows,_,_=client.collect(FIXTURE/"layout.pdf",journal,None)
            self.assertEqual(len(rows),PAGE_BATCH+1)
            self.assertEqual(offsets,[0,PAGE_BATCH])

    def test_ambiguous_submission_refuses_retry(self):
        client=object.__new__(DocMindClient)
        client.submit=lambda _: self.fail("must not resubmit")
        with tempfile.TemporaryDirectory() as path:
            journal=Path(path)/"job.json"
            journal.write_text('{"stage":"submitting"}')
            with self.assertRaisesRegex(RuntimeError,"no job ID"):
                client.collect(FIXTURE/"layout.pdf",journal,None)


class PipelineTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdftoppm"), "Poppler required")
    def test_parse_persist_archive_and_reuse(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            target=root/"layout.parsed"
            target.mkdir()
            doc=root/"layout.pdf"
            shutil.copyfile(FIXTURE/"layout.pdf",doc)
            legacy = target/".docmind"/signature(doc)
            bundle = legacy/"bundle"
            bundle.mkdir(parents=True)
            # If conversion reuses this unversioned bundle, it cannot publish.
            (bundle/"content_list.json").write_text('[]')
            journal = legacy/"job.json"
            journal.write_text('{"stage":"submitted","job":"prior"}')
            rag=SimpleNamespace(_persist_parsed_full_docs=AsyncMock())
            ctx=SimpleNamespace(
                doc_id=DOC_ID,file_path="layout.pdf",content_data={"parse_engine":"docmind"},
                pipeline_cancel_event=None,rag=rag,archive_source=AsyncMock(),
                resolve=lambda _: ResolvedSource(doc,"layout.pdf",target),
            )
            layouts,sizes=fixture()
            with patch("lightrag_docmind.parser.configured",return_value=True), patch(
                "lightrag_docmind.parser.DocMindClient"
            ) as sdk:
                sdk.return_value.collect.return_value=(layouts,sizes,None)
                first=asyncio.run(DocMindParser().parse(ctx))
                second=asyncio.run(DocMindParser().parse(ctx))
                self.assertEqual(sdk.call_count,1)
                self.assertEqual(sdk.return_value.collect.call_args.args[1],journal)
            self.assertEqual(journal.read_text(),'{"stage":"submitted","job":"prior"}')
            self.assertFalse(first.parse_stage_skipped)
            self.assertTrue(second.parse_stage_skipped)
            self.assertEqual(second.parse_engine,"docmind")
            self.assertTrue(Path(second.blocks_path).is_file())
            self.assertEqual(rag._persist_parsed_full_docs.await_count,2)
            self.assertEqual(ctx.archive_source.await_count,2)
            payload=rag._persist_parsed_full_docs.await_args.args[1]
            self.assertEqual(payload["parse_engine"],"docmind")
            self.assertIn("Simulated discharge",second.content)
