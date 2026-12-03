import json
import sys
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from openai import APIConnectionError, OpenAI, RateLimitError

from src.agent import AgentSettings, ask, call_tool, main
from src.agent_tools import PipelineTools
from src.schemas import TaskAccepted, TaskResponse, TaskStatus


def completion(message, reason="stop"):
    return httpx.Response(
        200,
        json={"choices": [{"index": 0, "finish_reason": reason, "message": message}]},
    )


def tool_request(call_id, name, args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def llm(handler):
    return OpenAI(
        api_key="unit-test",
        base_url="https://gateway.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )


def test_question_uses_queue_tool_then_returns_model_answer():
    tools = Mock(spec=PipelineTools)
    tools.get_queue_status.return_value = {"tasks_ready": 13, "dlq_ready": 2}

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert {t["function"]["name"] for t in body["tools"]} == {
            "get_queue_status",
            "submit_task",
            "get_task",
        }
        last = body["messages"][-1]
        if last["role"] == "user":
            return completion(tool_request("q1", "get_queue_status", {}), "tool_calls")
        assert last["tool_call_id"] == "q1"
        assert json.loads(last["content"]) == {"tasks_ready": 13, "dlq_ready": 2}
        return completion({"role": "assistant", "content": "Ожидают 13 задач, в DLQ — 2."})

    with llm(respond) as client:
        assert ask("Как очереди?", client, "test-model", tools) == "Ожидают 13 задач, в DLQ — 2."
    tools.get_queue_status.assert_called_once_with()
    tools.submit_task.assert_not_called()


def test_duplicate_tool_request_returns_one_receipt_and_can_read_result(capsys):
    tools = Mock(spec=PipelineTools)
    task_id = uuid4()
    tools.submit_task.return_value = TaskAccepted(task_id=task_id, status=TaskStatus.PENDING)
    tools.get_task.return_value = TaskResponse(
        task_id=task_id,
        status=TaskStatus.DONE,
        attempts=1,
        spans=[],
        model_name="detector",
        model_version="1",
        error=None,
        enqueued_at="2026-12-03T12:00:00Z",
        started_at=None,
        finished_at="2026-12-03T12:00:01Z",
    )
    calls = iter(
        [
            tool_request("s1", "submit_task", {"text": "example"}),
            tool_request("s2", "submit_task", {"text": "example"}),
            tool_request("g", "get_task", {"task_id": str(task_id)}),
        ]
    )

    def respond(request):
        last = json.loads(request.content)["messages"][-1]
        if last.get("tool_call_id") in {"s1", "s2"}:
            assert json.loads(last["content"]) == {"task_id": str(task_id), "status": "pending"}
        if last.get("tool_call_id") == "g":
            assert json.loads(last["content"])["status"] == "done"
            return completion({"role": "assistant", "content": f"Готово: {task_id}"})
        return completion(next(calls), "tool_calls")

    with llm(respond) as client:
        assert str(task_id) in ask("Проверь текст example", client, "test-model", tools)
    tools.submit_task.assert_called_once_with("example")
    tools.get_task.assert_called_once_with(task_id)
    assert capsys.readouterr().err.count(str(task_id)) == 1


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_task", '{"task_id":"wrong"}'),
        ("get_queue_status", '{"query":"other"}'),
        ("submit_task", '{"text":" "}'),
        ("submit_task", "{"),
        ("delete_queue", "{}"),
    ],
)
def test_invalid_call_does_not_execute(name, args):
    tools = Mock(spec=PipelineTools)
    assert "error" in json.loads(call_tool(name, args, tools, {}))
    assert not tools.mock_calls


@pytest.mark.parametrize("uncertain", [True, False])
def test_failed_submission_is_not_repeated(uncertain):
    tools = Mock(spec=PipelineTools)
    request = httpx.Request("POST", "http://app/api/v1/tasks")
    tools.submit_task.side_effect = (
        httpx.ReadTimeout("timeout", request=request)
        if uncertain
        else httpx.HTTPStatusError(
            "queue full",
            request=request,
            response=httpx.Response(503, headers={"Retry-After": "3"}),
        )
    )
    receipts = {}
    output = call_tool("submit_task", '{"text":"example"}', tools, receipts)
    assert "error" in json.loads(output)
    if not uncertain:
        assert json.loads(output) == {"error": "HTTP 503", "retry_after": "3"}
    assert call_tool("submit_task", '{"text":"example"}', tools, receipts) == output
    tools.submit_task.assert_called_once()


def test_bounded_loop_and_incomplete_response():
    tools = Mock(spec=PipelineTools)
    tools.get_queue_status.side_effect = ValueError("missing series")
    with llm(lambda _: completion(tool_request("q", "get_queue_status", {}), "tool_calls")) as c:
        with pytest.raises(ValueError, match="лимит"):
            ask("Очередь?", c, "model", tools)
    with llm(lambda _: completion({"role": "assistant", "content": "part"}, "length")) as c:
        with pytest.raises(ValueError, match="незавершённый"):
            ask("Очередь?", c, "model", tools)


def test_settings_read_environment_before_file(monkeypatch, tmp_path):
    path = tmp_path / "agent.env"
    path.write_text(
        "AGENT_LLM_BASE_URL=https://gateway.test/v1\nAGENT_LLM_MODEL=file-model\n"
        "AGENT_LLM_API_KEY=placeholder\n"
    )
    monkeypatch.delenv("AGENT_LLM_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("AGENT_LLM_MODEL", "selected-model")
    settings = AgentSettings(_env_file=path)
    assert str(settings.llm_base_url) == "https://gateway.test/v1"
    assert settings.llm_model == "selected-model"
    assert "placeholder" not in repr(settings)


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(200, json={"choices": []}), "пустой список"),
        (
            completion(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "custom", "id": "c", "custom": {"name": "x", "input": "y"}}
                    ],
                },
                "tool_calls",
            ),
            "неизвестный тип",
        ),
    ],
)
def test_unusable_gateway_reply(response, error):
    tools = Mock(spec=PipelineTools)
    with llm(lambda _: response) as client, pytest.raises(ValueError, match=error):
        ask("Очередь?", client, "model", tools)
    assert not tools.mock_calls


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("AGENT_LLM_MODEL", "test-model")
    monkeypatch.setenv("AGENT_LLM_API_KEY", "test-secret")
    monkeypatch.setattr(sys, "argv", ["agent", "Сколько задач?"])
    run = Mock(return_value="Ожидают две задачи.")
    monkeypatch.setattr("src.agent.ask", run)
    return run


def test_cli_prints_answer(cli, capsys):
    main()
    question, client, model, tools = cli.call_args.args
    assert (question, model) == ("Сколько задач?", "test-model")
    assert str(client.base_url) == "https://gateway.test/v1/"
    assert isinstance(tools, PipelineTools)
    assert capsys.readouterr().out.strip() == "Ожидают две задачи."


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (APIConnectionError(request=httpx.Request("POST", "https://gateway.test")), "подключиться"),
        (
            RateLimitError(
                "limit",
                response=httpx.Response(429, request=httpx.Request("POST", "https://gateway.test")),
                body=None,
            ),
            "HTTP 429",
        ),
        (ValueError("Некорректный ответ"), "Некорректный ответ"),
    ],
)
def test_cli_reports_errors(cli, capsys, error, message):
    cli.side_effect = error
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert message in output.err
    assert "test-secret" not in output.err
    assert not output.out


def test_empty_cli_question(cli, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["agent", " "])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    cli.assert_not_called()
