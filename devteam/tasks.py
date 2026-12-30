"""Rules for the task board: who may build a task, and what a valid plan looks like.

validate_task_board() is what a run needs to be able to execute a board (also one edited by a
person). check_plan() adds the rules an agent-written plan must meet; the project_manager gets a
violation back as a tool error, so it can correct the plan before anyone builds from it.
"""

from collections import defaultdict

from devteam.artifacts import available_stacks, stack_profile

ADVISORS = [
    "ecommerce_advisor",
    "saas_advisor",
    "services_advisor",
    "data_analytics_advisor",
    "ml_ai_advisor",
    "idp_advisor",
]
# Optional planning roles -> the document each writes. The Tech Lead decides if a project needs them.
DESIGNERS = {"api_designer": "api_contract", "ui_ux_designer": "ui_spec"}
BUILDERS = [
    "backend_dev",
    "frontend_dev",
    "database_dev",
    "integration_dev",
    "data_engineer",
    "ml_engineer",
    "llm_engineer",
    "deep_learning_engineer",
    "rl_engineer",
    "mlops_engineer",
    "cloud_engineer",
]
DEFAULT_BUILDER = "backend_dev"


def owner_of(task: dict) -> str:
    """The builder a task belongs to. A board edited by a person may leave owner_role out."""
    return task.get("owner_role") or DEFAULT_BUILDER


def validate_task_board(value: object) -> list[dict]:
    """Validate an edited human plan before it becomes approved graph state."""
    if not isinstance(value, list) or not value:
        raise ValueError("the task board must be a non-empty JSON array")
    tasks: list[dict] = []
    ids: set[str] = set()
    for index, task in enumerate(value, start=1):
        if not isinstance(task, dict):
            raise TypeError(f"task {index} must be a JSON object")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task {index} needs a non-empty string id")
        if task_id in ids:
            raise ValueError(f"duplicate task id: {task_id}")
        ids.add(task_id)
        if not isinstance(task.get("title"), str) or not task["title"].strip():
            raise ValueError(f"task {task_id} needs a non-empty title")
        if owner_of(task) not in BUILDERS:
            raise ValueError(f"task {task_id} has owner_role {owner_of(task)!r}; use one of {BUILDERS}")
        if "_delete" in task:
            raise ValueError("_delete is reserved for internal task-board updates")
        if task.get("status", "todo") != "todo":
            raise ValueError(f"task {task_id} must have status 'todo' before implementation starts")
        dependencies = task.get("depends_on", [])
        if not isinstance(dependencies, list) or not all(isinstance(dep, str) for dep in dependencies):
            raise ValueError(f"task {task_id} has invalid depends_on; use an array of task ids")
        normalized = dict(task)
        normalized["status"] = "todo"
        tasks.append(normalized)
    for task in tasks:
        missing = sorted(set(task.get("depends_on", [])) - ids)
        if missing:
            raise ValueError(f"task {task['id']} depends on unknown task ids: {', '.join(missing)}")

    dependencies = {task["id"]: task.get("depends_on", []) for task in tasks}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task_id: str) -> None:
        if task_id in visiting:
            raise ValueError(f"task dependencies contain a cycle through {task_id}")
        if task_id in visited:
            return
        visiting.add(task_id)
        for dependency in dependencies[task_id]:
            visit(dependency)
        visiting.remove(task_id)
        visited.add(task_id)

    for task_id in dependencies:
        visit(task_id)
    return tasks


def check_plan(value: object) -> list[dict]:
    """Validate a plan written by an agent. Raises ValueError/TypeError saying what to change."""
    tasks = validate_task_board(value)
    owners: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        profile = stack_profile(task.get("stack"))
        usable = [stack["name"] for stack in available_stacks(docker=False)]
        if not profile or profile["name"] not in usable:
            raise ValueError(f"task {task['id']} has stack {task.get('stack')!r}; use a Python stack profile: {usable}")
        for criterion in task.get("acceptance", []):
            owners[str(criterion)].append(task["id"])
    shared = {criterion: ids for criterion, ids in owners.items() if len(ids) > 1}
    if shared:
        listing = "; ".join(f"{criterion} is in {', '.join(ids)}" for criterion, ids in shared.items())
        raise ValueError(
            f"each criterion belongs to exactly one task, the one whose files make it pass ({listing}). "
            "Split by feature instead of by layer, so one task holds everything its criteria need"
        )
    return tasks
