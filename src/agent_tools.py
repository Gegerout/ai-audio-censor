"""Инструменты агента для очередей и задач конвейера."""

from dataclasses import dataclass
from uuid import UUID

import httpx

from src.schemas import TaskAccepted, TaskRequest, TaskResponse

QUEUE_QUERY = (
    'rabbitmq_detailed_queue_messages_ready{job="rabbitmq",vhost="/",queue=~"tasks|tasks[.]dlq"}'
    ' and on(job, instance) (up{job="rabbitmq"} == 1)'
)


@dataclass
class PipelineTools:
    api: httpx.Client
    prometheus: httpx.Client

    def get_queue_status(self) -> dict[str, int]:
        """Число сообщений, ожидающих доставки, в рабочей очереди и DLQ."""
        response = self.prometheus.get("/api/v1/query", params={"query": QUEUE_QUERY})
        response.raise_for_status()
        samples = response.json()["data"]["result"]
        counts = {sample["metric"]["queue"]: int(sample["value"][1]) for sample in samples}
        if counts.keys() != {"tasks", "tasks.dlq"}:
            raise ValueError("Нет метрик обеих очередей RabbitMQ")
        return {"tasks_ready": counts["tasks"], "dlq_ready": counts["tasks.dlq"]}

    def submit_task(self, text: str) -> TaskAccepted:
        """Поставить текст на проверку и получить идентификатор задачи."""
        task = TaskRequest(text=text)
        response = self.api.post("/api/v1/tasks", json=task.model_dump())
        response.raise_for_status()
        return TaskAccepted.model_validate_json(response.content)

    def get_task(self, task_id: UUID) -> TaskResponse:
        """Получить состояние задачи и найденные воркером фрагменты."""
        response = self.api.get(f"/api/v1/tasks/{task_id}")
        response.raise_for_status()
        return TaskResponse.model_validate_json(response.content)
