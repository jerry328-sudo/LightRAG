"""Conservative front-matter evidence for catalogue records and list previews."""

import re
import unicodedata
from pathlib import PurePosixPath
from datetime import date

_STD_NAME = re.compile(
    r"^(?P<body>GB/T|GB|IEC|IEEE)\s*"
    r"(?P<number>\d{3,6}(?:[.-]\d{1,4})*?)[-:](?P<year>(?:19|20)\d{2})"
    r"(?:\s*/?\s*(?P<add>AMD|COR)\s*(?P<seq>\d+)[-:](?P<addyear>(?:19|20)\d{2}))?"
    r"(?=$|[\s（(\u3400-\u9fff])", re.I,
)
_THESIS_NAME = re.compile(r"^(?:19|20)\d{2}-([\u3400-\u9fff]{2,8})-(.+)$")
_THESIS = re.compile(r"博士\s*学位\s*论文|doctoral\s+dissertation|ph\.?\s*d\.?\s+thesis", re.I)
_STD = re.compile(r"国际标准|国家标准|international standard|ieee standard", re.I)
_ABSTRACT = re.compile(r"^\s*(?:#{1,6}\s*)?(?:摘\s*要(?:\s|$|<)|abstract\s*$)", re.I | re.M)
_PUBLISHED = re.compile(r"((?:19|20)\d{2})[-年/.](\d{1,2})[-月/.](\d{1,2})日?\s*(?:发布|issued)")
_EFFECTIVE = re.compile(r"((?:19|20)\d{2})[-年/.](\d{1,2})[-月/.](\d{1,2})日?\s*(?:实施|effective)")
_TAGS = re.compile(r"<(?:drawing|image|equation|table)\b[^\n]*|<br\s*/?>", re.I)


def _stem(file_path):
    return PurePosixPath((file_path or "").replace("\\", "/")).stem


def _norm(text):
    return unicodedata.normalize("NFKC", text).translate(str.maketrans("－–—−", "----"))


def _compact(text):
    text = re.sub(
        r"\$\s*\\mathrm\{([A-Za-z]+)\}\s*_\{(\d+)\}\s*\$",
        r"\1\2", text,
    )
    return re.sub(r"\s+", "", _norm(text)).casefold()


def format_profile(text, file_path=""):
    """Bound inspection to front matter; do not mistake references for cover data."""
    front = _norm(_TAGS.sub("\n", text[:32000]))
    compact = _compact(front)
    name = _stem(file_path)
    sm = _STD_NAME.match(_norm(name))
    cover = "\n".join(front.splitlines()[:100])
    if sm and _STD.search(cover):
        body, number, year, add, seq, addyear = sm.groups()
        body = body.upper()
        exact = bool(re.search(
            rf"(?<!\w){re.escape(body)}\s*{re.escape(number)}\s*[:\-]\s*{year}(?!\d)",
            cover, re.I,
        ))
        if body == "IEC" and not exact:
            self_ref = (
                rf"{'Amendment' if add.upper() == 'AMD' else 'Corrigendum'}"
                rf"\s+{seq}\s+to\s+IEC\s*{re.escape(number)}\s*:\s*{year}(?!\d)"
                if add else rf"International Standard\s+IEC\s*{re.escape(number)}(?![\d.-])"
            )
            own_number = re.search(self_ref, front, re.I)
            rights_year = re.search(rf"Copyright\s*©\s*{addyear or year}\s+IEC\b", cover, re.I)
            exact = bool(own_number and rights_year)
        supplement_label = bool(re.search(r"\b(?:AMENDMENT|CORRIGENDUM)\s+\d+", cover, re.I))
        if add:
            word = "AMENDMENT" if add.upper() == "AMD" else "CORRIGENDUM"
            labels = set(re.findall(r"\b(AMENDMENT|CORRIGENDUM)\s+(\d+)", cover, re.I))
            suffix_confirmed = ((word, seq) in {(x.upper(), y) for x, y in labels}
                                and bool(re.search(rf"Copyright\s*©\s*{addyear}\s+{re.escape(body)}\b|{add}\s*{seq}\s*[:\-]\s*{addyear}", cover, re.I)))
        else:
            suffix_confirmed = not supplement_label
        evidence = {"document_type": "standard", "type_details": {}}
        if exact and suffix_confirmed:
            code = f"{body} {number}" + (f"-{year}" if body in {"GB", "GB/T", "IEEE"} else f":{year}")
            if add:
                code += f"/{add.upper()}{seq}:{addyear}"
            evidence["identifiers"] = [{"type": "standard_number", "value": code}]
        for key, pattern in (("published_date", _PUBLISHED), ("effective_date", _EFFECTIVE)):
            dates = set(pattern.findall(cover))
            if len(dates) != 1:
                continue
            try:
                value = date(*(int(x) for x in dates.pop())).isoformat()
            except ValueError:
                continue
            if key == "published_date":
                evidence[key] = value
            else:
                evidence["type_details"][key] = value
        return "standard", evidence

    tm = _THESIS_NAME.match(name)
    if _THESIS.search(cover) and (tm or re.search(
        r"(?:作者姓名|论文作者|指导教师|supervised by)", cover, re.I,
    )):
        evidence = {"document_type": "other", "document_subtype": "doctoral dissertation"}
        author, title = tm.groups() if tm else ("", "")
        title = title.replace("PbO_2", "PbO₂").strip()
        title_token = _compact(title)
        if title_token and title_token in compact:
            evidence["title"] = title
        if author and re.search(r"(?:作者姓名|论文作者|作者)[:：]" + re.escape(author), compact):
            evidence["contributors"] = [{"name": author, "role": "author"}]
        months = set(re.findall(r"(?m)^\s*((?:19|20)\d{2})\s*年\s*(\d{1,2})\s*月\s*$", cover))
        if len(months) == 1:
            year, month = months.pop()
            if 1 <= int(month) <= 12:
                evidence["published_date"] = f"{year}-{int(month):02d}"
        return "thesis", evidence
    return "standard" if sm else "", {}


def priority_front_matter(text, profile):
    if not profile:
        return ""
    refs = _TAGS.sub("\n", text[:32000])
    if profile == "standard":
        return refs[:4500]
    for match in _ABSTRACT.finditer(refs):
        after = refs[match.end():].lstrip(" \t\n#<>")
        if re.match(r"^\s*(?:[.\u2026·]{2,}|[ivxlcdm]+(?:\s|$))", after, re.I):
            continue
        if after.startswith("br>"):
            after = after[3:].lstrip()
        if not re.search(r"[\u3400-\u9fff]", after[:180]):
            continue
        lead = refs[:1600].encode("utf-8")[:2300].decode("utf-8", errors="ignore")
        abstract = after.encode("utf-8")[:6200].decode("utf-8", errors="ignore")
        return lead + "\n\n[Chinese abstract]\n" + abstract
    return refs[:3000]


def catalogue_preview(file_path, fallback, catalogue, job):
    """Only the list projection changes; the indexed and source text stay intact."""
    record = catalogue if isinstance(catalogue, dict) else {}
    summary, title = record.get("summary"), record.get("title")
    summary = summary.strip() if isinstance(summary, str) else ""
    title = title.strip() if isinstance(title, str) else ""
    if summary:
        return summary[:600]
    name = _stem(file_path)
    if _STD_NAME.match(_norm(name)) or _THESIS_NAME.match(name) or (job == "failed" and title):
        return title or name or fallback
    return fallback
