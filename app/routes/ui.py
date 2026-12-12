"""UI routes."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from app.controllers.ui_controller import get_index_html

router = APIRouter(tags=["ui"])


@router.get("/", response_class=HTMLResponse)
async def index() -> str:
    return await get_index_html()
