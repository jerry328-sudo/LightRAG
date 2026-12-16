"""MinerU engine adapter (implements ExternalParserBase hooks)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lightrag.constants import MINERU_RAW_DIR_SUFFIX, PARSER_ENGINE_MINERU
from lightrag.parser.base import ParseContext, ParseResult
from lightrag.parser.external._common import env_bool
from lightrag.parser.external._base import ExternalParserBase

if TYPE_CHECKING:
    from lightrag.sidecar.ir import IRDoc


class MinerUParser(ExternalParserBase):
    engine_name = PARSER_ENGINE_MINERU
    raw_dir_suffix = MINERU_RAW_DIR_SUFFIX
    force_reparse_env = "LIGHTRAG_FORCE_REPARSE_MINERU"

    async def parse(self, ctx: ParseContext) -> ParseResult:
        if env_bool("LIGHTRAG_MINERU_DOCMIND_FALLBACK", False):
            from lightrag_docmind.fallback import parse_with_fallback

            return await parse_with_fallback(ctx, super().parse)
        return await super().parse(ctx)

    def is_bundle_valid(
        self,
        raw_dir: Path,
        source_path: Path,
        *,
        engine_params: "Mapping[str, Any] | None" = None,
    ) -> bool:
        from lightrag.parser.external.mineru import is_bundle_valid

        return is_bundle_valid(raw_dir, source_path, overrides=engine_params)

    async def download_into(
        self,
        raw_dir: Path,
        source_path: Path,
        *,
        upload_name: str,
        engine_params: "Mapping[str, Any] | None" = None,
    ) -> None:
        from lightrag.parser.external.mineru import MinerURawClient

        await MinerURawClient(overrides=engine_params).download_into(
            raw_dir, source_path, upload_name=upload_name
        )

    def build_ir(self, raw_dir: Path, document_name: str) -> "IRDoc":
        from lightrag.parser.external.mineru import MinerUIRBuilder

        return MinerUIRBuilder().normalize_from_workdir(
            raw_dir, document_name=document_name
        )
