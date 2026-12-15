import json
import sqlite3
from pathlib import Path
from typing import Literal

import litellm
from pydantic import BaseModel, Field, ValidationError

from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig


class EvidenceRef(BaseModel):
    trajectory_id: str
    source: Literal["initial_input", "command", "output", "submission", "evaluation", "evaluation_output"]
    action_id: int | None
    note: str
    start_line: int | None = None
    end_line: int | None = None


class Comparison(BaseModel):
    id: str
    stage: str
    topic: str
    success_behavior: str
    failure_behavior: str
    interpretation: str
    evidence_refs: list[EvidenceRef]
    uncertainties: list[str]


class BothFailedComparison(BaseModel):
    id: str
    stage: str
    topic: str
    failure_a_behavior: str
    failure_b_behavior: str
    interpretation: str
    evidence_refs: list[EvidenceRef]
    uncertainties: list[str]


class Lesson(BaseModel):
    id: str
    title: str
    finding: str
    rationale: str
    comparison_ids: list[str]
    boundaries: list[str]


class Analysis(BaseModel):
    task_summary: str
    comparisons: list[Comparison] = Field(
        description="Complete evidence-backed comparisons with no count limit, independent of lesson selection."
    )
    lessons: list[Lesson] = Field(
        description="Evidence-backed comparative findings suitable for later skill synthesis. "
        "May be empty; do not fill the limit."
    )
    limitations: list[str]


class BothFailedAnalysis(Analysis):
    comparisons: list[BothFailedComparison]


def analysis_schema(mode: str):
    return BothFailedAnalysis if mode == "both-failed" else Analysis


class ReadSteps(BaseModel):
    trajectory_id: str
    action_ids: list[int] = Field(min_length=1)


class ReadActionOutput(BaseModel):
    trajectory_id: str
    action_id: int


class ReadEvaluationOutput(BaseModel):
    trajectory_id: str
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


def get_tools(max_lessons: int = 3, mode: str = "contrastive") -> list[dict]:
    tools = [
        {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": schema.model_json_schema()},
        }
        for name, description, schema in [
            ("read_steps", "Re-read complete original steps by action ID, without their outputs.", ReadSteps),
            ("read_action_output", "Read the complete stored output of one historical action.", ReadActionOutput),
            (
                "read_evaluation_output",
                "Read stored post-submission test output (Pro: failure details only), optionally by line range.",
                ReadEvaluationOutput,
            ),
            (
                "submit_analysis",
                "Submit the final structured analysis and finish. Call this tool alone.",
                analysis_schema(mode),
            ),
        ]
    ]
    for tool in tools:
        if tool["function"]["name"] == "submit_analysis":
            tool["function"]["parameters"]["properties"]["lessons"]["maxItems"] = max_lessons
    return tools


class AnalysisModelConfig(LitellmModelConfig):
    max_lessons: int = 3
    analysis_mode: Literal["contrastive", "both-failed"] = "contrastive"


class AnalysisModel(LitellmModel):
    def __init__(self, **kwargs):
        super().__init__(config_class=AnalysisModelConfig, **kwargs)

    def _query(self, messages: list[dict], **kwargs):
        return litellm.completion(
            model=self.config.model_name,
            messages=messages,
            tools=get_tools(self.config.max_lessons, self.config.analysis_mode),
            **(self.config.model_kwargs | kwargs),
        )

    def _parse_actions(self, response) -> list[dict]:
        try:
            return [
                {
                    "name": call.function.name,
                    "arguments": json.loads(call.function.arguments),
                    "tool_call_id": call.id,
                }
                for call in response.choices[0].message.tool_calls or []
            ]
        except json.JSONDecodeError as exc:
            raise FormatError(
                {
                    "role": "user",
                    "content": f"Invalid JSON in tool call arguments: {exc}. Retry with valid JSON arguments.",
                    "extra": {"interrupt_type": "FormatError"},
                }
            ) from exc


class AnalysisEnvironment:
    def __init__(
        self,
        db: Path,
        max_lessons: int = 3,
        *,
        trajectories: list[dict] | None = None,
        mode: str = "contrastive",
    ):
        self.db = db.resolve()
        self.max_lessons = max_lessons
        self.analysis_type = analysis_schema(mode)
        self.steps: dict[str, dict[int, dict]] = {}
        for trajectory in trajectories or []:
            trajectory_id = trajectory["trajectory_id"]
            if trajectory_id in self.steps:
                raise ValueError(f"Duplicate trajectory ID: {trajectory_id}")
            self.steps[trajectory_id] = {}
            for step in trajectory["turns"]:
                if step["id"] in self.steps[trajectory_id]:
                    raise ValueError(f"Duplicate action ID {step['id']} in trajectory {trajectory_id}")
                self.steps[trajectory_id][step["id"]] = step

    def execute(self, action: dict, cwd: str = "") -> dict:
        if action["name"] == "read_evaluation_output":
            args = ReadEvaluationOutput.model_validate(action["arguments"])
            if args.end_line is not None and args.end_line < args.start_line:
                return {
                    "output": json.dumps(
                        {
                            "error": "end_line must be at least start_line. Correct the line range and retry read_evaluation_output.",
                            **args.model_dump(),
                        }
                    ),
                    "returncode": 1,
                    "exception_info": "ValueError",
                }
            connection = sqlite3.connect(f"{self.db.as_uri()}?mode=ro", uri=True)
            try:
                row = connection.execute(
                    "SELECT output_text FROM evaluation_outputs WHERE trajectory_id = ?", (args.trajectory_id,)
                ).fetchone()
            finally:
                connection.close()
            lines = row[0].splitlines() if row is not None else []
            end = min(args.end_line or len(lines), len(lines))
            return {
                "output": json.dumps(
                    {
                        "trajectory_id": args.trajectory_id,
                        "found": row is not None,
                        "line_count": len(lines),
                        "lines": [{"line": i + 1, "text": lines[i]} for i in range(args.start_line - 1, end)],
                    }
                ),
                "returncode": 0,
                "exception_info": "",
            }
        if action["name"] == "read_steps":
            try:
                args = ReadSteps.model_validate(action["arguments"])
            except ValidationError as error:
                return {
                    "output": json.dumps(
                        {
                            "error": "Invalid read_steps arguments. action_ids must be a non-empty list, e.g. [17]. Correct the arguments and retry.",
                            "details": error.errors(include_input=False, include_url=False),
                        }
                    ),
                    "returncode": 1,
                    "exception_info": "ValidationError",
                }
            steps = self.steps.get(args.trajectory_id, {})
            return {
                "output": json.dumps(
                    {
                        "trajectory_id": args.trajectory_id,
                        "results": [
                            {
                                "action_id": action_id,
                                "found": action_id in steps,
                                **({"step": steps[action_id]} if action_id in steps else {}),
                            }
                            for action_id in args.action_ids
                        ],
                    }
                ),
                "returncode": 0,
                "exception_info": "",
            }
        if action["name"] == "submit_analysis":
            try:
                analysis = self.analysis_type.model_validate(action["arguments"])
            except ValidationError as error:
                return {
                    "output": json.dumps(
                        {
                            "accepted": False,
                            "error": "Invalid analysis structure. Correct the listed fields and call submit_analysis again. Array fields, including boundaries, must be lists, even for one item.",
                            "details": error.errors(include_input=False, include_url=False),
                        }
                    ),
                    "returncode": 1,
                    "exception_info": "ValidationError",
                }
            if len(analysis.lessons) > self.max_lessons:
                raise ValueError(f"Expected at most {self.max_lessons} lessons, got {len(analysis.lessons)}")
            submission = analysis.model_dump_json(exclude_defaults=True)
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )
        if action["name"] != "read_action_output":
            raise ValueError(f"Unknown tool: {action['name']}")
        args = ReadActionOutput.model_validate(action["arguments"])
        connection = sqlite3.connect(f"{self.db.as_uri()}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT output_json FROM outputs WHERE trajectory_id = ? AND action_id = ?",
                (args.trajectory_id, args.action_id),
            ).fetchone()
        finally:
            connection.close()
        return {
            "output": json.dumps(
                {
                    **args.model_dump(),
                    "found": row is not None,
                    **({"output": json.loads(row[0])} if row is not None else {}),
                }
            ),
            "returncode": 0,
            "exception_info": "",
        }

    def get_template_vars(self, **kwargs) -> dict:
        return {"max_lessons": self.max_lessons, **kwargs}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": {"db": str(self.db), "max_lessons": self.max_lessons}}}}
