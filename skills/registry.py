from .base import Skill
from .external_loader import load_external_skills
from .general_skill import GENERAL_SKILL
from .knowledge_skill import KNOWLEDGE_SKILL
from .memory_skill import MEMORY_SKILL


BUILTIN_SKILL_REGISTRY: dict[str, Skill] = {
    GENERAL_SKILL.name: GENERAL_SKILL,
    KNOWLEDGE_SKILL.name: KNOWLEDGE_SKILL,
    MEMORY_SKILL.name: MEMORY_SKILL,
}


def _merged_registry() -> dict[str, Skill]:
    registry = dict(BUILTIN_SKILL_REGISTRY)
    registry.update(load_external_skills())
    return registry


SKILL_REGISTRY = _merged_registry()


def get_skill(name: str) -> Skill:
    return _merged_registry()[name]


def list_skills() -> list[Skill]:
    return list(_merged_registry().values())
