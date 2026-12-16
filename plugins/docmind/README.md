# DocMind (basic) PDF parser for LightRAG

This optional plugin is disabled by default. It does not change routing or
replace MinerU/Mathpix merely by being present in the checkout. To stage it
later, install this package into a test LightRAG environment with the repository's
compatible LightRAG version and system Poppler (pdftoppm), set
LIGHTRAG_DOCMIND_ENABLED=1, supply ALIBABA_CLOUD_ACCESS_KEY_ID and
ALIBABA_CLOUD_ACCESS_KEY_SECRET in that environment, and explicitly select
the docmind engine for test PDFs. Do not commit credentials.

SubmitDocParserJobAdvance sends the local PDF (neutral filename), status
is polled asynchronously, and GetDocParserResult is paginated. Both paid
enhancements are disabled. The paid-job journal is keyed by file contents
and provider options; normalized conversion output is separately versioned
so adapter changes rebuild it using the existing job ID. If
submission is interrupted before the job ID is saved, reconcile the job
in the service console before clearing its marker. A restart may resume
a known job; no automatic paid resubmission.

DocMind's page images establish the coordinate grid, not the indexed image
bytes. Figures are rendered locally from original PDF pages, captions and
notes are associated by known labels and geometry, and the resulting
content_list.json and images/ are consumed by the existing MinerU reader.
A clearly labeled multi-panel group uses a single union crop. Conservative
edge-to-edge caption association preserves both page anchors in one native
block and indexes the caption text once. Unmatched captions/notes remain searchable
as text and generate a warning instead of being misassigned. The normalized
cache never downloads images from vendor-returned URLs. DocMind can
reconstruct approximate chart values in a figure's text payload even when
the PDF has no corresponding printed values. The adapter deliberately
excludes all figure-provided text from searchable content, including
otherwise useful in-figure labels. The original crop, figure anchor and
separately detected caption are retained. Standalone body text and
structured tables are unaffected. LightRAG records the actual parse engine
as docmind.

Explicit, non-overlapping structured cell bounds produce native HTML tables
with row/column spans. For flattened tables, the readable grid remains
searchable and an original-page crop is archived when the table has usable
coordinates. Find that image through the table sidecar's
`extras.docmind_source_crop.path`; this does not add a drawing or an index
chunk, and the current UI does not automatically display the extra field.
The adapter does not infer spans from repeated cells or turn heatmaps labeled
as figures into structural tables. Missing grids use original-page crops.
Captions/layout inference
and OCR are not guaranteed identical to MinerU. Cross-page table joins,
ambiguous multi-column captions, rotated/cropped scans, and production
ingest/search should be tested before changing the default. No automatic
enhancement or fallback provider is configured.

### Optional MinerU official queue fallback

Keep the existing MinerU PDF routing. Add
`LIGHTRAG_DOCMIND_ENABLED=true` and `LIGHTRAG_MINERU_DOCMIND_FALLBACK=true`
to enable the paid fallback in that knowledge-base service. A PDF first
uses MinerU (including its existing cache). Only continuously observed
official `pending` for `LIGHTRAG_MINERU_QUEUE_FALLBACK_SECONDS` (default
300 seconds) triggers DocMind. Upload/file availability, missing responses,
active parsing or conversion, provider failures and network errors are
not counted as a queue. Local MinerU and explicit per-document overrides
are not switched. The fallback never updates or writes a second copy of
the document from a late MinerU result. After a paid submission, a retry
reuses its journal; ambiguous submissions are not sent a second time.
The plain MinerU route is restored by switching the fallback flag off.
