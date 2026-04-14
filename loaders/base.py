from dataclasses import dataclass


@dataclass(frozen=True)
class SourceConfig:
    type: str
    path: str
    category: str = "external"
