from __future__ import annotations

import argparse
import base64
import json
import urllib.request

from ac2.runtime import Message, Task
from ac2.sdk import Client, DatasetNotFoundError
from datasets import load_dataset
from swebench.harness.test_spec.test_spec import make_test_spec

SOURCE = "princeton-nlp/SWE-bench_Multimodal"
SOURCE_REVISION = "aa2db68940196b6b59ae3f577faa0c25157bdd50"
SMOKE_TASKS = (
    "chartjs__Chart.js-8162",
    "diegomura__react-pdf-433",
    "markedjs__marked-1435",
)
# Left out; the README gives the reason for each.
DROPPED = (
    "Automattic__wp-calypso-21635",
    "Automattic__wp-calypso-23991",
    "diegomura__react-pdf-1552",
    "processing__p5.js-3680",
    "processing__p5.js-3709",
    "processing__p5.js-4561",
    "processing__p5.js-5771",
    "processing__p5.js-5855",
)
IMAGE_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}

# Timeouts and resources are the ones Harbor's SWE-bench adapter uses.
TASK_TOML = """\
schema_version = "1.1"

[task]
name = "swe-bench-multimodal/{instance_id}"

[verifier]
timeout_sec = 3000.0

[agent]
timeout_sec = 3000.0
# With internet access, a model downloads the upstream fix; harness.py allows only the model's host.
network_mode = "no-network"

[environment]
build_timeout_sec = 1800.0
cpus = 1
memory_mb = 4096
storage_mb = 10240
"""

DOCKERFILE = """\
FROM {image}
WORKDIR /testbed
RUN curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh
RUN mkdir -p /logs
# The image makes every file executable; without this, git status and git diff list every file.
RUN git config core.fileMode false
# OpenCode's grep and glob tools download this build of ripgrep on first use; the agent has no network by then.
RUN curl -LsSf https://github.com/BurntSushi/ripgrep/releases/download/15.1.0/ripgrep-15.1.0-x86_64-unknown-linux-musl.tar.gz \\
    | tar -xz -C /usr/local/bin --strip-components=1 ripgrep-15.1.0-x86_64-unknown-linux-musl/rg
# The agent's shells source this (BASH_ENV in harness.py) to use the repo's Node, as the tests do.
RUN echo "export PATH=$(dirname "$(command -v node)"):\\$PATH" > /etc/repo-node.sh
"""

# eval.sh is the SWE-bench eval script; parse.py grades its log as the SWE-bench harness does.
TEST_SH = """\
#!/bin/bash
bash /tests/eval.sh > /logs/verifier/eval.log 2>&1
/root/.local/bin/uv run /tests/parse.py /logs/verifier/eval.log
"""

PARSE_PY = """\
# /// script
# requires-python = ">=3.11"
# dependencies = ["swebench==4.1.0"]
# [tool.uv]
# exclude-newer = "2026-12-01T00:00:00Z"
# ///
import json
import sys

from swebench.harness.grading import get_eval_report
from swebench.harness.test_spec.test_spec import make_test_spec

with open("/tests/config.json") as f:
    instance = json.load(f)
instance_id = instance["instance_id"]
prediction = {"instance_id": instance_id, "model_name_or_path": "harbor", "model_patch": ""}
report = get_eval_report(make_test_spec(instance), prediction, sys.argv[1], include_tests_status=True)
with open("/logs/verifier/report.json", "w") as f:
    json.dump(report, f, indent=2)
with open("/logs/verifier/reward.txt", "w") as f:
    f.write("1" if report[instance_id]["resolved"] else "0")
"""

SOLVE_SH = """\
#!/bin/bash
set -euo pipefail
cd /testbed
git apply --verbose - <<'EOF_GOLD_PATCH'
{patch}
EOF_GOLD_PATCH
"""


def download_screenshot(url: str) -> tuple[bytes, str] | None:
    # Some hosts reject urllib's default User-Agent.
    request = urllib.request.Request(url, headers={"User-Agent": "swebench-multimodal"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            extension = IMAGE_EXTENSIONS.get(response.headers.get_content_type())
            return (response.read(), extension) if extension else None
    except OSError as exc:
        print(f"Keeping {url}: {exc}")
        return None


def harbor_task(row: dict) -> dict:
    """Returns the Harbor task directory for one instance as AC2 env_params."""
    instance_id = row["instance_id"]
    instruction = row["problem_statement"]
    spec = make_test_spec(row, namespace="swebench")
    dockerfile = DOCKERFILE.format(image=spec.instance_image_key)
    binary_files = {}
    # Some issues list the same screenshot twice.
    urls = dict.fromkeys(json.loads(row["image_assets"])["problem_statement"])
    for url in urls:
        screenshot = download_screenshot(url)
        if screenshot is None:
            continue
        data, extension = screenshot
        name = f"{len(binary_files) + 1}.{extension}"
        binary_files[f"environment/issue_screenshots/{name}"] = base64.b64encode(
            data
        ).decode("ascii")
        instruction = instruction.replace(url, f"/testbed/issue_screenshots/{name}")
    if binary_files:
        # In the repo, where agents look for them, but ignored by git.
        dockerfile += (
            "COPY issue_screenshots/ /testbed/issue_screenshots/\n"
            "RUN echo issue_screenshots/ >> .git/info/exclude\n"
        )
        # Without this, gpt-6-luna never opened the screenshots in a smoke eval.
        instruction += (
            "\n\nThe issue's screenshots are image files in /testbed/issue_screenshots/."
            " Open them to see what the reporter saw.\n"
        )
    return {
        "name": instance_id,
        "files": {
            "instruction.md": instruction,
            "task.toml": TASK_TOML.format(instance_id=instance_id),
            "environment/Dockerfile": dockerfile,
            "tests/test.sh": TEST_SH,
            "tests/eval.sh": spec.eval_script,
            "tests/parse.py": PARSE_PY,
            "tests/config.json": json.dumps(row, indent=2),
            "solution/solve.sh": SOLVE_SH.format(patch=row["patch"].rstrip("\n")),
        },
        "binary_files": binary_files,
    }


def load_rows() -> list[dict]:
    rows = load_dataset(SOURCE, split="dev", revision=SOURCE_REVISION)
    return sorted(rows, key=lambda row: row["instance_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="swebench-multimodal")
    args = parser.parse_args()

    tasks = []
    for row in load_rows():
        if row["instance_id"] in DROPPED:
            continue
        env_params = harbor_task(row)
        tasks.append(
            Task(
                id=row["instance_id"],
                input=[
                    Message(role="user", content=env_params["files"]["instruction.md"])
                ],
                env_params=env_params,
            )
        )
    smoke = [task for task in tasks if task.id in SMOKE_TASKS]
    # Every fifth of the other tasks is held out for evaluation, so the smoke tasks stay in training.
    heldout = [task for task in tasks if task not in smoke][::5]
    train = [task for task in tasks if task not in heldout]

    client = Client(project=args.project)
    for name, dataset_tasks in (
        ("swebench-multimodal-train", train),
        ("swebench-multimodal-heldout", heldout),
        ("swebench-multimodal-smoke", smoke),
    ):
        try:
            client.datasets.get(name)
        except DatasetNotFoundError:
            client.datasets.create(
                name,
                description="SWE-bench Multimodal tasks run through Harbor by an AC2-hosted harness.",
            )
        client.datasets.add_tasks(name, tasks=dataset_tasks)
        print(f"Uploaded {len(dataset_tasks)} tasks to {args.project}/{name}")


if __name__ == "__main__":
    main()
