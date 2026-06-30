import uuid
from pydantic import BaseModel, Field
from typing import Optional


class Identity(BaseModel):
    value:         str
    identity_type: str
    evidence:      Optional[str] = None
    memory_id:     str = Field(default_factory=lambda: str(uuid.uuid4()))