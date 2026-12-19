"""An example AC2 dataset row. Import this function in your dataset setup."""

from ac2.runtime import Message, Task


def ticket_task() -> Task:
    return Task(
        name="evening-ticket",
        input=[Message(role="user", content="Book the 8 pm show for Lee.")],
        grader_params={"guest": "Lee", "show": "Evening"},
    )
