from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime, timezone
import uuid

from schemas.identity import Identity


class Preference(BaseModel):
    value:      str
    category:   str
    confidence: float = Field(ge=0.0, le=1.0)
    source:     Optional[str] = None
    memory_id:  str = Field(default_factory=lambda: str(uuid.uuid4()))


class Task(BaseModel):
    task_id:       str
    task:          str
    status:        str = "in-progress"
    subtasks_done: List[str] = []
    next_step:     Optional[str] = None
    confidence:    float = Field(ge=0.0, le=1.0)
    source:        Optional[str] = None
    memory_id:     str = Field(default_factory=lambda: str(uuid.uuid4()))


class Goal(BaseModel):
    value:      str
    status:     str = "active"
    confidence: float = Field(ge=0.0, le=1.0)
    source:     Optional[str] = None
    memory_id:  str = Field(default_factory=lambda: str(uuid.uuid4()))


class Entity(BaseModel):
    name:        str
    entity_type: str
    confidence:  float = Field(ge=0.0, le=1.0)
    source:      Optional[str] = None
    memory_id:   str = Field(default_factory=lambda: str(uuid.uuid4()))


class Fact(BaseModel):
    value:      str
    fact_type:  str = "general"
    subject:    Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    source:     Optional[str] = None
    memory_id:  str = Field(default_factory=lambda: str(uuid.uuid4()))


class ReasoningChain(BaseModel):
    conclusion:     str
    reasoning_type: str
    steps:          List[str] = []
    confidence:     float = Field(ge=0.0, le=1.0)
    source:         Optional[str] = None
    memory_id:      str = Field(default_factory=lambda: str(uuid.uuid4()))


class MemoryState(BaseModel):
    # Stream 1 — User preferences & persona
    identities:  List[Identity]  = []
    preferences: List[Preference] = []

    # Stream 2 — Active tasks & goals
    tasks: List[Task] = []
    goals: List[Goal] = []

    # Stream 3 — Key entities & facts
    entities: List[Entity] = []
    facts:    List[Fact]   = []

    # Stream 4 — Reasoning chains
    reasoning_chains: List[ReasoningChain] = []

    # Fixed: datetime.utcnow() is deprecated in Python 3.12+
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )