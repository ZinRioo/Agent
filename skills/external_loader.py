from .base import Skill
from .external_config import EXTERNAL_SKILLS_PATH, load_json_file


def load_external_skills() -> dict[str, Skill]:
    raw = load_json_file(EXTERNAL_SKILLS_PATH, [])

    registry: dict[str, Skill] = {}
    for item in raw:
        if not item.get("enabled", True):
            continue
        skill = Skill(
            name=item["name"],
            label=item["label"],
            description=item["description"],
            allowed_tools=tuple(item.get("allowed_tools", [])),
            system_prompt=item.get("system_prompt", ""),
            source="external",
            adapter=item["adapter"],
            adapter_config=item["adapter_config"],
        )
        registry[skill.name] = skill
    return registry
