"""Optional DocMind PDF engine. Installation alone does not enable it."""
import os
import shutil

from lightrag.parser.registry import ParserSpec, register_parser

CREDENTIAL_NAMES = ("ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIBABA_CLOUD_ACCESS_KEY_SECRET")


def configured():
    return (
        os.getenv("LIGHTRAG_DOCMIND_ENABLED", "").lower() in {"1", "true", "yes"}
        and bool(shutil.which("pdftoppm"))
        and all(os.getenv(key, "").strip() for key in CREDENTIAL_NAMES)
    )


def register():
    register_parser(
        ParserSpec(
            engine_name="docmind",
            impl="lightrag_docmind.parser:DocMindParser",
            suffixes=frozenset({"pdf"}),
            queue_group="docmind",
            concurrency=1,
            endpoint_configured=configured,
            endpoint_requirement=lambda: "LIGHTRAG_DOCMIND_ENABLED, RAM credentials and pdftoppm",
        )
    )
