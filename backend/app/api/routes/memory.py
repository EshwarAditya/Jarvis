from typing import Optional, Dict, Any, List
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.memory.manager import MemoryManager

router = APIRouter(tags=["memory"])

manager: MemoryManager = MemoryManager()


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., description="The textual content of the memory")
    mem_type: str = Field(default="personal_fact", description="Category/type (preference, personal_fact, instruction, project_context)")
    category: str = Field(default="general", description="Logical group/category")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Arbitrary metadata dict")
    importance: float = Field(default=1.0, ge=0.0, le=2.0, description="Memory importance score multiplier")


class MemoryUpdateRequest(BaseModel):
    content: Optional[str] = Field(default=None, description="Updated memory text")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Updated metadata dict")
    category: Optional[str] = Field(default=None, description="Updated category")
    importance: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Updated importance")


@router.post("/memory", response_model=dict)
async def add_memory(payload: MemoryCreateRequest, request: Request) -> dict:
    """Add a new memory entry.
    The *mem_type* should be one of: preference, personal_fact, instruction, project_context.
    """
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    mid = mgr.add_memory(
        payload.content,
        mem_type=payload.mem_type,
        metadata=payload.metadata,
        category=payload.category,
        importance=payload.importance,
    )
    if not mid:
        raise HTTPException(status_code=400, detail="Memory content invalid or contains sensitive/blocked data")
    return {"id": mid, "status": "added"}


@router.get("/memories", response_model=dict)
async def list_memories(
    request: Request,
    mem_type: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    active_only: bool = Query(default=True),
    limit: Optional[int] = Query(default=None, ge=1, le=200),
) -> dict:
    """List memories, optionally filtered by type and category."""
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    memories = mgr.list_memories(mem_type=mem_type, category=category, active_only=active_only, limit=limit)
    return {"memories": memories}


@router.get("/memories/search", response_model=dict)
async def search_memories(
    request: Request,
    q: str = Query(..., description="Search query string"),
    limit: int = Query(default=5, ge=1, le=20),
    min_score: float = Query(default=0.15, ge=0.0, le=1.0),
    mem_type: Optional[str] = Query(default=None),
) -> dict:
    """Search memories semantically with relevance ranking."""
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    results = mgr.search_memory(q, mem_type=mem_type, limit=limit, min_score=min_score)
    return {"results": results, "query": q}


@router.get("/memory/{memory_id}", response_model=dict)
async def get_memory(memory_id: str, request: Request) -> dict:
    """Retrieve a single memory by id."""
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    mem = mgr.get_memory(memory_id)
    if mem is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"memory": mem}


@router.put("/memory/{memory_id}", response_model=dict)
async def update_memory(memory_id: str, payload: MemoryUpdateRequest, request: Request) -> dict:
    """Update a memory's content and/or metadata."""
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    updated = mgr.update_memory(
        memory_id,
        content=payload.content,
        metadata=payload.metadata,
        category=payload.category,
        importance=payload.importance,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Memory not found or update rejected")
    return {"id": memory_id, "status": "updated"}


@router.delete("/memory/{memory_id}", response_model=dict)
async def delete_memory(memory_id: str, request: Request) -> dict:
    """Soft‑delete a memory (marks it inactive)."""
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    deleted = mgr.delete_memory(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"id": memory_id, "status": "deleted"}


@router.delete("/memories", response_model=dict)
async def clear_memories(request: Request) -> dict:
    """Hard‑delete all memories."""
    mem_mgr = getattr(getattr(request.app, "state", None), "agent", None)
    mgr = getattr(mem_mgr, "_memory", manager) if mem_mgr else manager
    count = mgr.clear_memories()
    return {"deleted": count, "status": "cleared"}