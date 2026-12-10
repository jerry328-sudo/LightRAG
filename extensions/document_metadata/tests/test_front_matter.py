import json

import pytest

from extensions.document_metadata.extract import extract_metadata
from extensions.document_metadata.front_matter import catalogue_preview, format_profile


@pytest.mark.asyncio
async def test_thesis_uses_title_page_and_abstract_not_first_ocr_line():
    data = """# 无意义的识别字串

## 吉林大学博士学位论文
作者姓名：王明
指导教师：李林
论文答辩日期：2024年6月1日

# 电极材料研究
## 摘 要

本文用循环伏安研究电极材料。
"""
    seen = []
    async def complete(system, message):
        seen.append(json.loads(message))
        return json.dumps({"title": "无意义的识别字串", "published_date": "2024-06-01",
                           "summary": "用循环伏安研究电极材料。"})
    out = await extract_metadata(data, complete, source_file="2024-王明-电极材料研究.pdf")
    assert out["title"] == "电极材料研究"
    assert out["contributors"] == [{"name": "王明", "role": "author"}]
    assert "published_date" not in out
    assert "本文用循环伏安" in seen[-1]["front_matter_priority"]
    assert catalogue_preview("2024-王明-电极材料研究.pdf", "无意义的识别字串", out, "done") == out["summary"]
    assert "无意义" not in catalogue_preview("2024-王明-电极材料研究.pdf", "无意义的识别字串", {}, "pending")


def test_standard_identifiers_and_dates_are_distinct():
    body = "# 国家标准\nGB/T 12345-2020\n2020-07-01 发布\n2021-01-01 实施\n另见 GB/T 55555-2020"
    kind, out = format_profile(body, "GB/T 12345-2020 标准.pdf".replace("/", "／"))
    # A Windows-safe name may use full-width slash; NFKC restores it.
    assert kind == "standard"
    assert out["identifiers"] == [{"type": "standard_number", "value": "GB/T 12345-2020"}]
    assert out["published_date"] == "2020-07-01"
    assert out["type_details"]["effective_date"] == "2021-01-01"


def test_standard_amendment_never_collapses_to_base():
    body = "# INTERNATIONAL STANDARD\n# AMENDMENT 1\nCopyright © 2024 IEC\nAmendment 1 to IEC 61427-2:2015 has been prepared"
    assert format_profile(body, "IEC 61427-2-2015 AMD1-2024（仅修正案）.pdf")[1]["identifiers"][0]["value"] == "IEC 61427-2:2015/AMD1:2024"
    assert "identifiers" not in format_profile(body, "IEC 61427-2-2015.pdf")[1]
    assert "identifiers" not in format_profile(body, "IEC 61427-2-2015 AMD2-2024.pdf")[1]


@pytest.mark.asyncio
async def test_article_keeps_existing_extraction_prompt_and_preview_fallback():
    seen = []
    async def complete(system, message):
        seen.append(json.loads(message))
        return '{"document_type":"paper","title":"A regular article"}'
    doc = await extract_metadata("A regular article\nSome results.", complete, source_file="regular.pdf")
    assert doc["title"] == "A regular article"
    assert "document_profile" not in seen[0]
    assert catalogue_preview("regular.pdf", "original extracted preview", {}, None) == "original extracted preview"
