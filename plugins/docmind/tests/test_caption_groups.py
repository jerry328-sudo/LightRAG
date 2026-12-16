from lightrag_docmind import layout


def row(index, typ, box, text="", page=0):
    x0, y0, x1, y1 = box
    return {"pageNum": page, "index": index, "type": typ, "text": text,
            "pos": [{"x": x0, "y": y0}, {"x": x1, "y": y1}]}


def test_split_caption_groups_panels_and_never_enters_next_table(tmp_path, monkeypatch):
    crops = []
    monkeypatch.setattr(layout, "crop_pdf", lambda pdf, output, pg, size, box: crops.append(box))
    rows = [
        row(1, "figure", [100, 100, 480, 480], "A"),
        row(2, "figure", [481, 100, 900, 480], "B"),
        row(3, "figure_note", [110, 488, 200, 504], "FIGURE 2"),
        row(4, "figure_note", [110, 505, 500, 518], "Measured trajectories."),
        row(5, "figure_name", [100, 550, 200, 566], "TABLE 1 Lifetimes."),
        row(6, "table", [100, 570, 700, 700], "|n|v|\n|---|---|\n|1|2|"),
        row(7, "figure_note", [100, 710, 300, 730], "doi:10.1234/example.t001"),
    ]
    out, _ = layout.make_bundle(rows, {0: (1000, 1000)}, tmp_path / "unused", tmp_path / "out")
    fig, table = out
    assert crops == [[100, 100, 900, 480], [100, 570, 700, 700]]
    assert fig["image_caption"] == ["FIGURE 2 Measured trajectories."]
    assert table["table_caption"] == ["TABLE 1 Lifetimes."]
    assert table["table_body"] == [["n", "v"], ["1", "2"]]
    assert table["table_footnote"] == ["doi:10.1234/example.t001"]


def test_unaligned_split_caption_and_separated_panels_stay_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "crop_pdf", lambda *_: None)
    rows = [
        row(1, "figure", [100, 100, 340, 480], "A"),
        row(2, "figure", [520, 100, 900, 480], "B"),
        row(3, "figure_name", [110, 488, 200, 504], "FIGURE 2"),
        row(4, "figure_name", [520, 505, 900, 518], "Separate typed note."),
    ]
    out, _ = layout.make_bundle(rows, {0: (1000, 1000)}, tmp_path / "unused", tmp_path / "out")
    images = [r for r in out if r["type"] == "image"]
    assert len(images) == 2
    assert not any("FIGURE 2 Separate" in r["caption"] for r in images)


def test_pdf_numbered_caption_requires_visible_position_and_ignores_provider_prose(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "crop_pdf", lambda *_: None)
    monkeypatch.setattr(layout, "source_numbered_captions",
                        lambda *_: [("FIGURE 1 Original printed caption.", [103, 418, 400, 453]),
                                    ("FIGURE 8 Wrong column.", [700, 418, 880, 450])])
    pdf = tmp_path / "sample.pdf"
    pdf.touch()
    rows = [
        row(1, "figure", [100, 170, 120, 190], "# 1. Introduction [concept name]"),
        row(2, "figure", [100, 130, 500, 440], "# 图 1\n\nInvented prose.\n\nAxis values."),
    ]
    out, warnings = layout.make_bundle(rows, {0: (1000, 1000)}, pdf, tmp_path / "out")
    assert len(out) == 1
    assert out[0]["image_caption"] == ["FIGURE 1 Original printed caption."]
    assert "text" not in out[0]  # Vendor-generated chart transcriptions are not indexed.
    assert out[0]["docmind_caption_position"]["page_idx"] == 0
    assert warnings["tiny_unlabeled_first_page_graphic"] == 1
