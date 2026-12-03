import json
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from src.agent_tools import PipelineTools
from src.schemas import TaskStatus


@pytest.fixture
def tools_with_handler():
    clients = []

    def build(handler):
        transport = httpx.MockTransport(handler)
        api = httpx.Client(base_url="http://app:8000", transport=transport)
        prometheus = httpx.Client(base_url="http://prometheus:9090", transport=transport)
        clients.extend([api, prometheus])
        return PipelineTools(api, prometheus)

    yield build
    for client in clients:
        client.close()


@pytest.mark.parametrize(
    ("sample_counts", "expected"),
    [
        ({"tasks.dlq": 2, "tasks": 7}, {"tasks_ready": 7, "dlq_ready": 2}),
        ({"tasks": 0, "tasks.dlq": 0}, {"tasks_ready": 0, "dlq_ready": 0}),
        ({"tasks": 7}, None),
        ({}, None),
    ],
)
def test_queue_status(tools_with_handler, sample_counts, expected):
    def respond(request):
        assert request.method == "GET"
        assert (request.url.host, request.url.path) == ("prometheus", "/api/v1/query")
        assert "rabbitmq_detailed_queue_messages_ready" in request.url.params["query"]
        samples = [
            {"metric": {"queue": name}, "value": [1000, str(count)]}
            for name, count in sample_counts.items()
        ]
        return httpx.Response(200, json={"status": "success", "data": {"result": samples}})

    tools = tools_with_handler(respond)
    if expected is None:
        with pytest.raises(ValueError, match="Нет метрик"):
            tools.get_queue_status()
    else:
        assert tools.get_queue_status() == expected


def test_submit_and_read_task(tools_with_handler):
    task_id = uuid4()

    def respond(request):
        assert request.url.host == "app"
        if request.method == "POST":
            assert request.url.path == "/api/v1/tasks"
            assert json.loads(request.content) == {"text": "example"}
            return httpx.Response(202, json={"task_id": str(task_id), "status": "pending"})
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/tasks/{task_id}"
        return httpx.Response(
            200,
            json={
                "task_id": str(task_id),
                "status": "done",
                "attempts": 1,
                "spans": [{"start": 0, "end": 7, "text": "example"}],
                "model_name": "detector",
                "model_version": "1",
                "error": None,
                "enqueued_at": "2026-12-03T12:00:00Z",
                "started_at": "2026-12-03T12:00:01Z",
                "finished_at": "2026-12-03T12:00:02Z",
            },
        )

    tools = tools_with_handler(respond)
    accepted = tools.submit_task("example")
    assert accepted.task_id == task_id and accepted.status is TaskStatus.PENDING
    result = tools.get_task(accepted.task_id)
    assert result.status is TaskStatus.DONE and result.spans[0].text == "example"


def test_invalid_text_never_reaches_api(tools_with_handler):
    tools = tools_with_handler(lambda _: pytest.fail("Неожиданный запрос к API"))
    with pytest.raises(ValidationError):
        tools.submit_task(" ")


def test_queue_full_preserves_retry_after(tools_with_handler):
    requests = []

    def respond(request):
        requests.append(request.method)
        return httpx.Response(503, headers={"Retry-After": "6"})

    with pytest.raises(httpx.HTTPStatusError) as error:
        tools_with_handler(respond).submit_task("example")
    assert error.value.response.status_code == 503
    assert error.value.response.headers["Retry-After"] == "6"
    assert requests == ["POST"]
