"""HuggingGPT-inspired `/api/v1/tasks/*` planning and EasyTool concise catalog endpoints."""
from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.agent.task_planner import format_concise_tool_instructions, plan_request

router = APIRouter(prefix="/tasks", tags=["tasks"])


class TaskPlanRequest(BaseModel):
    request: str = Field(..., min_length=1, max_length=4000, description="User request to decompose into a DAG plan.")


@router.post("/plan")
async def create_task_plan(payload: TaskPlanRequest) -> dict:
    """Stage 1 & 2 (HuggingGPT-style): return a planned task DAG without executing it."""
    plan = plan_request(payload.request)
    return plan.to_dict()


@router.get("/tools-concise")
async def list_concise_tools(request: Request) -> dict:
    """EasyTool-style concise instruction cards for every registered tool."""
    tool_mgr = getattr(request.app.state.agent, "_tool_manager", None)
    tools = tool_mgr.registry.list_tools() if tool_mgr is not None else {}
    cards = format_concise_tool_instructions(tools)
    return {"count": len(cards), "tools": cards}


@router.get("/skills")
async def list_skills() -> dict:
    """OpenJarvis-style skills catalog + `<available_skills>` XML."""
    from app.tools.skills import BUILTIN_SKILLS, get_catalog_xml

    items = [
        {"name": s.name, "description": s.description, "params": list(s.params), "tags": list(s.tags)}
        for s in BUILTIN_SKILLS.values()
    ]
    return {"count": len(items), "skills": items, "xml": get_catalog_xml()}


@router.get("/doctor")
async def doctor_report() -> dict:
    """JARVIS-master-inspired self-diagnostic health report (zero secrets exposed)."""
    from app.tools.doctor import run_doctor

    return run_doctor()
