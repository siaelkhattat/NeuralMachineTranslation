from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Literal, TypedDict
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, field_validator

from .services import Delivery, EXAMPLE, ModelUnavailable, Settings, TranslationError, Translator, daily_email

STATIC = Path(__file__).with_name("static")


class Report(TypedDict, total=False):
    id: str
    original: str
    draft: str
    subject: str
    recipient: str
    transport: str
    status: str
    receipt: dict


class DraftInput(BaseModel):
    text: str = Field(max_length=1500)

    @field_validator("text")
    @classmethod
    def strip_update(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a workplace update in Arabizi.")
        return value.strip()


class ReviewInput(BaseModel):
    action: Literal["approve", "discard"]
    draft: str = Field(default="", max_length=3000)


def workflow(translator: Translator, delivery: Delivery, saver: SqliteSaver):
    def translate(state: Report):
        subject, draft = daily_email(translator.translate(state["original"]), translator.settings)
        return {"draft": draft, "subject": subject, "status": "awaiting_review"}

    def review(state: Report):
        decision = interrupt({"draft": state["draft"], "recipient": state["recipient"], "subject": state.get("subject", "Work update")})
        if decision["action"] == "discard":
            return {"status": "discarded"}
        return {"draft": decision["draft"], "status": "approved"}

    def deliver(state: Report):
        receipt = delivery.deliver(
            state["id"], state["recipient"], state["draft"], state["transport"],
            subject=state.get("subject", "Work update"),
        )
        return {"status": receipt["status"], "receipt": receipt}

    return (
        StateGraph(Report)
        .add_node("translate", translate)
        .add_node("review", review)
        .add_node("deliver", deliver)
        .add_edge(START, "translate")
        .add_edge("translate", "review")
        .add_conditional_edges("review", lambda state: state["status"], {"approved": "deliver", "discarded": END})
        .add_edge("deliver", END)
        .compile(checkpointer=saver)
    )


def config_for(draft_id: UUID):
    return {"configurable": {"thread_id": str(draft_id)}}


def create_app(settings: Settings | None = None):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or Settings.from_env()
        config.state_dir.mkdir(parents=True, exist_ok=True)
        translator, delivery = Translator(config), Delivery(config)
        connection = sqlite3.connect(config.state_dir / "workflow.sqlite3", check_same_thread=False)
        try:
            app.state.settings = config
            app.state.translator = translator
            app.state.delivery = delivery
            app.state.graph = workflow(translator, delivery, SqliteSaver(connection))
            app.state.approval_lock = Lock()
            yield
        finally:
            connection.close()

    app = FastAPI(title="Darija Reports", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/settings")
    def ui_settings(request: Request):
        settings = request.app.state.settings
        return {
            "recipient": settings.recipient, "transport": settings.transport,
            "model_label": "Demo translation" if settings.demo else settings.model_label,
            "demo": settings.demo, "model_ready": request.app.state.translator.ready, "example": EXAMPLE,
        }

    def get_draft(request: Request, draft_id: UUID):
        graph = request.app.state.graph
        snapshot = graph.get_state(config_for(draft_id))
        if not snapshot.values:
            raise HTTPException(status_code=404, detail="Draft not found.")
        return snapshot

    @app.post("/api/drafts", status_code=201)
    def new_draft(payload: DraftInput, request: Request):
        config = request.app.state.settings
        draft_id = uuid4()
        try:
            request.app.state.graph.invoke(
                {"id": str(draft_id), "original": payload.text,
                 "recipient": config.recipient, "transport": config.transport},
                config=config_for(draft_id),
            )
        except TranslationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ModelUnavailable as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return get_draft(request, draft_id).values

    @app.get("/api/drafts/{draft_id}")
    def read_draft(draft_id: UUID, request: Request):
        return get_draft(request, draft_id).values

    @app.post("/api/drafts/{draft_id}/review")
    def review_draft(draft_id: UUID, payload: ReviewInput, request: Request):
        graph = request.app.state.graph
        config = config_for(draft_id)
        with request.app.state.approval_lock:
            snapshot = get_draft(request, draft_id)
            status = snapshot.values.get("status")
            if status == "awaiting_review":
                draft = payload.draft.strip()
                if payload.action == "approve" and not draft:
                    raise HTTPException(status_code=422, detail="Enter an English draft before confirming.")
                graph.invoke(Command(resume={"action": payload.action, "draft": draft}), config=config)
            elif status == "approved" and snapshot.next and payload.action == "approve":
                graph.invoke(None, config=config)
            return get_draft(request, draft_id).values

    @app.get("/api/drafts/{draft_id}/preview")
    def download_preview(draft_id: UUID, request: Request):
        snapshot = get_draft(request, draft_id)
        path = request.app.state.delivery.preview_path(str(draft_id))
        if snapshot.values.get("status") != "saved_preview" or not path.is_file():
            raise HTTPException(status_code=404, detail="Email preview unavailable.")
        return FileResponse(path, filename="work-update.eml", media_type="message/rfc822")

    return app


app = create_app()
