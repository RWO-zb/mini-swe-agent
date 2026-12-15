import json
from pathlib import Path
from typing import NoReturn, TypeVar

import litellm
from pydantic import BaseModel

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.litellm_model import LitellmModel


class SynthesisModel(LitellmModel):
    def __init__(self, tools: list[dict], **kwargs):
        super().__init__(**kwargs)
        self.tools = tools

    def _query(self, messages: list[dict], **kwargs):
        return litellm.completion(
            model=self.config.model_name, messages=messages, tools=self.tools, **(self.config.model_kwargs | kwargs)
        )

    def _parse_actions(self, response) -> list[dict]:
        choice = response.choices[0]
        calls = choice.message.tool_calls or []
        error = ""
        arguments = None
        if len(calls) != 1:
            error = f"Expected exactly one tool call; received {len(calls)}."
        elif calls[0].function.name not in {tool["function"]["name"] for tool in self.tools}:
            error = f"Unknown tool: {calls[0].function.name}."
        else:
            try:
                arguments = json.loads(calls[0].function.arguments)
            except (json.JSONDecodeError, TypeError) as exception:
                error = f"Invalid tool arguments JSON: {exception}."
            if not error and not isinstance(arguments, dict):
                error = "Tool arguments must be a JSON object."
        if error:
            raise FormatError(
                {
                    "role": "user",
                    "content": error + " Use one of the provided tools. "
                    "Call exactly one tool per response with a JSON object; do not finish with plain text. "
                    f"Finish reason: {choice.finish_reason}.",
                    "extra": {"interrupt_type": "FormatError", "tool_call_count": len(calls)},
                }
            )
        return [{"name": calls[0].function.name, "arguments": arguments, "tool_call_id": calls[0].id}]


Result = TypeVar("Result", bound=BaseModel)


def refinement_tool(name: str, description: str, schema: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema.model_json_schema()},
    }


class RefinementFailed(ValueError):
    """An agent run ended before accepting a submission."""


def run_refinement(
    payload: dict,
    prompt: str,
    tools: list[dict],
    environment,
    schema: type[Result],
    config: dict,
    trace: Path,
    model_class=SynthesisModel,
) -> Result:
    system = prompt + "\nWrite in " + config["language"] + "."
    task = json.dumps(payload, ensure_ascii=False)
    limit = config.get("max_input_chars")
    if limit is not None and len(task) + len(system) + len(json.dumps(tools)) > limit:
        raise ValueError("Refinement input exceeds max_input_chars")
    agent = DefaultAgent(
        model_class(tools=tools, **config["model"]),
        environment,
        system_template=system,
        instance_template="{{ task }}",
        output_path=trace,
        step_limit=config["step_limit"],
        cost_limit=config["cost_limit"],
    )
    outcome = agent.run(task)
    if outcome["exit_status"] != "Submitted":
        raise RefinementFailed(
            f"Refinement ended with {outcome['exit_status']} after {agent.n_calls} calls "
            f"(step limit {agent.config.step_limit}, estimated cost ${agent.cost:.6f}, "
            f"cost limit ${agent.config.cost_limit:g}). See {trace.resolve()}"
        )
    return schema.model_validate_json(outcome["submission"])


class RefinementEnvironment:
    def get_template_vars(self, **kwargs) -> dict:
        return kwargs

    def serialize(self) -> dict:
        return {}

    def execute(self, action: dict, cwd: str = "") -> dict:
        try:
            return self.handle(action["name"], action["arguments"])
        except ValueError as error:
            return {"output": str(error), "returncode": 1, "exception_info": "InvalidToolArguments"}

    def handle(self, name: str, arguments: dict) -> dict:
        raise NotImplementedError

    def submit(self, result: BaseModel) -> NoReturn:
        data = result.model_dump_json()
        raise Submitted({"role": "exit", "content": data, "extra": {"exit_status": "Submitted", "submission": data}})
