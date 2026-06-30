from pydantic import BaseModel


class Identity(BaseModel):
    value: str
    identity_type: str
    evidence: str