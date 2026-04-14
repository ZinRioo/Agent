from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Skill:
    name: str
    label: str
    description: str
    allowed_tools: tuple[str, ...]
    system_prompt: str
    source: str = "builtin"
    adapter: str | None = None
    adapter_config: dict[str, Any] | None = None
