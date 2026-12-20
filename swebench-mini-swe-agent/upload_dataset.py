from __future__ import annotations

import argparse
import asyncio

from ac2.runtime import Message, Task
from ac2.sdk import Client, DatasetNotFoundError
from harbor.models.job.config import DatasetConfig
from harbor.models.task.task import Task as HarborTask
from harbor.tasks.client import TaskClient

DEFAULT_DATASET = "swebench-mini-swe-agent-smoke"
# A Hub package, not a git-backed registry dataset: AC2's hosted sandbox has no git.
HARBOR_DATASET = "swe-bench/swe-bench-verified"
HARBOR_REF = "sha256:b934b0cc3dc800fe945eaf9f1623329db97ee3133c706d20644524c7759fb341"
SMOKE_TASKS = ("astropy__astropy-12907", "django__django-11099")


async def load_tasks(instance_ids: list[str]) -> list[Task]:
    dataset = DatasetConfig(
        name=HARBOR_DATASET,
        ref=HARBOR_REF,
        task_names=[f"swe-bench/{instance_id}" for instance_id in instance_ids],
    )
    task_ids = [config.get_task_id() for config in await dataset.get_task_configs()]
    downloads = await TaskClient().download_tasks(task_ids)
    return [
        Task(
            id=task_id.get_name().split("/")[-1],
            input=[Message(role="user", content=HarborTask(path).instruction)],
            env_params={
                "name": HARBOR_DATASET,
                "ref": HARBOR_REF,
                "task_name": task_id.get_name(),
            },
        )
        for task_id, path in zip(task_ids, downloads.paths, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="swebench-mini-swe-agent")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--instance-id", action="append", default=[])
    args = parser.parse_args()

    tasks = asyncio.run(load_tasks(args.instance_id or list(SMOKE_TASKS)))
    if not tasks:
        parser.error("No SWE-bench Verified tasks matched")

    client = Client(project=args.project)
    try:
        client.datasets.get(args.dataset)
    except DatasetNotFoundError:
        client.datasets.create(
            args.dataset,
            description="SWE-bench Verified tasks run through Harbor by an AC2-hosted harness.",
        )
    client.datasets.add_tasks(args.dataset, tasks=tasks)
    print(f"Uploaded {len(tasks)} task(s) to {args.project}/{args.dataset}")


if __name__ == "__main__":
    main()
