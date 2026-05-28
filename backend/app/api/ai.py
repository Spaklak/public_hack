from __future__ import annotations

from fastapi import APIRouter, Query

from app.ai import dataset_card, roadmap
from app.api._common import ensure_state
from app.schemas import DatasetCardResponse


router = APIRouter(prefix="/datasets", tags=["ai"])


@router.post("/{version_id}/ai/roadmap")
def post_ai_roadmap(version_id: str) -> dict:
    state = ensure_state(version_id)
    result = roadmap.generate(state)
    return {
        "version_id": version_id,
        **result,
    }


@router.post("/{version_id}/ai/card", response_model=DatasetCardResponse)
def post_ai_card(version_id: str, force: bool = Query(default=False)) -> DatasetCardResponse:
    state = ensure_state(version_id)

    if not force and state.ai_card_markdown and state.ai_card_status == "ok":
        return DatasetCardResponse(
            version_id=version_id,
            markdown=state.ai_card_markdown,
            generated_at=state.ai_card_generated_at or dataset_card.now_iso(),
            status="ok",
            cached=True,
        )

    result = dataset_card.generate(state)
    state.ai_card_markdown = result["markdown"]
    state.ai_card_status = result["status"]
    state.ai_card_generated_at = dataset_card.now_iso()

    return DatasetCardResponse(
        version_id=version_id,
        markdown=result["markdown"],
        generated_at=state.ai_card_generated_at,
        status=result["status"],
        cached=False,
        error=result.get("error"),
        model=result.get("model"),
    )


@router.get("/{version_id}/ai/card", response_model=DatasetCardResponse)
def get_ai_card(version_id: str) -> DatasetCardResponse:
    state = ensure_state(version_id)
    if state.ai_card_markdown:
        return DatasetCardResponse(
            version_id=version_id,
            markdown=state.ai_card_markdown,
            generated_at=state.ai_card_generated_at or dataset_card.now_iso(),
            status=state.ai_card_status or "ok",
            cached=True,
        )
    # not generated yet — return empty status so UI can show CTA
    return DatasetCardResponse(
        version_id=version_id,
        markdown="",
        generated_at=dataset_card.now_iso(),
        status="not_generated",
        cached=False,
    )
