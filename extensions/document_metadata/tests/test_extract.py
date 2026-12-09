import json

import pytest

from extensions.document_metadata.extract import extract_metadata


pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_full_text_retains_grounded_metadata_and_leaves_unknowns_empty():
    body = (
        "# The Circuit Archive\n"
        "Érica Xu, editor. Published June 2023 by Alba Editions."
        "\nISBN 9781234567897. https://example.org/archive\n"
        "# Method\nAll measurements used a single\nreference device."
    )

    async def complete(system, user):
        assert json.loads(user) == {"stage": "full", "text": body}
        return json.dumps(
            {
                "title": "The Circuit Archive",
                "document_type": "book",
                "document_subtype": None,
                "contributors": [
                    {"name": "Érica Xu", "role": "editor"},
                    {"name": "Invented Author", "role": "author"},
                ],
                "published_date": "2023-06",
                "publisher": "Alba Editions",
                "identifiers": [
                    {"type": "isbn", "value": "9781234567897"},
                    {"type": "doi", "value": "10.123/invented"},
                ],
                "source_urls": [
                    "https://example.org/archive",
                    "https://example.org/invented",
                ],
                "overall_confidence": "medium",
                "evidence_strength": "weak",
                "evidence": [
                    {
                        "claim": "Measurements used a single device.",
                        "short_quote": "used a single reference device",
                        "supports_field": "overall_confidence",
                        "source_location": {"section": "Method", "page": None},
                    },
                    {
                        "claim": "The cataloguer is verified.",
                        "short_quote": "Approved by the assessor",
                        "supports_field": "evidence_strength",
                    },
                ],
                "review_status": "manually_verified",
                "domain_details": {"external_validation": False, "failures": 0},
            }
        )

    result = await extract_metadata(body, complete)
    assert result == {
        "title": "The Circuit Archive",
        "document_type": "book",
        "contributors": [{"name": "Érica Xu", "role": "editor"}],
        "published_date": "2023-06",
        "publisher": "Alba Editions",
        "identifiers": [{"type": "isbn", "value": "9781234567897"}],
        "source_urls": ["https://example.org/archive"],
        "overall_confidence": "medium",
        "evidence": [
            {
                "claim": "Measurements used a single device.",
                "short_quote": "used a single reference device",
                "supports_field": "overall_confidence",
                "source_location": {"section": "Method"},
            }
        ],
        "domain_details": {"external_validation": False, "failures": 0},
        "review_status": "machine_assessed",
        "assessment_source": {"kind": "model"},
    }


@pytest.mark.asyncio
async def test_long_document_every_utf8_section_contributes_to_result():
    body = "# 内容\n" + "核🌲⼏文本" * 15 + "\n\n# 章节\n" + "参考📖文档" * 18
    sections = []
    combined = []

    async def complete(system, user):
        request = json.loads(user)
        if request["stage"] == "section":
            sections.append(request["text"])
            assert len(request["text"].encode("utf-8")) <= 33
            return json.dumps({"parts": [request["part"]]})
        parts = [number for record in request["records"] for number in record["parts"]]
        if request["stage"] == "combine":
            combined.append(parts)
            return json.dumps({"parts": parts})
        assert request["stage"] == "final"
        return json.dumps({"domain_details": {"parts_reviewed": parts}})

    result = await extract_metadata(body, complete, max_input_bytes=33)
    assert "".join(sections) == body
    assert combined
    assert result["domain_details"]["parts_reviewed"] == list(
        range(1, len(sections) + 1)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response", ["broken", "[]", '{"domain_details":{"missing":NaN}}']
)
async def test_invalid_model_output_is_reported_for_retry(response):
    async def complete(system, user):
        return response

    with pytest.raises(ValueError, match="not a valid JSON object"):
        await extract_metadata("# Parsed contents", complete)


@pytest.mark.asyncio
@pytest.mark.parametrize("spaced_section", [False, True])
async def test_multisection_extraction_accepts_larger_final_record(spaced_section):
    stages = []
    finding = "结果" * 2300

    async def complete(system, user):
        stage = json.loads(user)["stage"]
        stages.append(stage)
        if stage == "section":
            return (" " * 13_000 if spaced_section else "") + '{"observations":["Recorded measurement"]}'
        return json.dumps({"domain_details": {"finding": finding}}, ensure_ascii=False)

    metadata = await extract_metadata("First measurement. Second measurement.", complete, max_input_bytes=20)
    assert stages == ["section", "section", "final"]
    assert metadata["domain_details"] == {"finding": finding}


@pytest.mark.asyncio
async def test_oversized_final_response_retries_only_the_final_request():
    calls = []

    async def complete(system, user):
        request = json.loads(user)
        calls.append((request, system))
        if request["stage"] == "section":
            return json.dumps({"observations": [request["text"]]})
        if len(calls) == 3:
            return json.dumps({"summary": "x" * 25_000})
        return json.dumps({"summary": "Final synthesis"})

    metadata = await extract_metadata("First measurement. Second measurement.", complete, max_input_bytes=20)
    assert [request["stage"] for request, _ in calls] == ["section", "section", "final", "final"]
    assert calls[2][0] == calls[3][0]
    assert "Keep your response below 12000 UTF-8 bytes" in calls[3][1]
    assert metadata["summary"] == "Final synthesis"


@pytest.mark.asyncio
@pytest.mark.parametrize("title_doi", [True, False])
async def test_doi_uses_parsed_front_matter_and_discards_cited_dois(title_doi):
    body = "# Battery catalogue\n"
    if title_doi:
        body += "DOI: 10.9876/Article.123\n"
    body += "# Abstract\nMeasurements from the study.\n# References\nDOI: 10.1234/cited.456"

    async def complete(system, user):
        return '{"identifiers":[{"type":"DOI","value":"10.1234/cited.456"}]}'

    metadata = await extract_metadata(body, complete)
    expected = [{"type": "doi", "value": "10.9876/article.123"}] if title_doi else None
    assert metadata.get("identifiers") == expected
    if title_doi:
        assert metadata["field_sources"]["identifiers"]["doi"]["kind"] == "parsed_title_page"
