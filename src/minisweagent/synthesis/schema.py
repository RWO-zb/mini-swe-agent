from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Line = Annotated[Text, Field(pattern=r"^[^\r\n]+$")]


class Pair(BaseModel):
    task_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")]


class Evidence(BaseModel):
    trajectory_id: Text
    source: Literal["initial_input", "command", "output", "submission", "evaluation", "evaluation_output"]
    action_id: int | None
    note: str
    start_line: int | None = None
    end_line: int | None = None


class Comparison(BaseModel):
    id: Text
    stage: str
    topic: str
    success_behavior: str
    failure_behavior: str
    interpretation: str
    evidence_refs: list[Evidence]
    uncertainties: list[str]


class BothFailedComparison(BaseModel):
    id: Text
    stage: str
    topic: str
    failure_a_behavior: str
    failure_b_behavior: str
    interpretation: str
    evidence_refs: list[Evidence]
    uncertainties: list[str]


class Lesson(BaseModel):
    id: Text
    title: Text
    finding: str
    rationale: str
    comparison_ids: list[Text] = Field(min_length=1)
    boundaries: list[str]


class Report(BaseModel):
    schema_version: Literal["2.0", "2.1"]
    mode: Literal["contrastive", "both-failed"] = "contrastive"
    pair: Pair
    task_summary: Text
    comparisons: list[Comparison | BothFailedComparison]
    lessons: list[Lesson]
    limitations: list[str]

    def payload(self) -> dict:
        for records in (self.comparisons, self.lessons):
            if len({item.id for item in records}) != len(records):
                raise ValueError("Duplicate IDs in report")
        used = {key for lesson in self.lessons for key in lesson.comparison_ids}
        missing = used - {item.id for item in self.comparisons}
        if missing:
            raise ValueError(f"Unknown comparison IDs: {sorted(missing)}")
        return self.model_dump(include={"mode", "task_summary", "lessons", "limitations"}, exclude_defaults=True) | {
            "comparisons": [item.model_dump(exclude_defaults=True) for item in self.comparisons if item.id in used]
        }


class SubmissionFields(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SkillEntry(SubmissionFields):
    lesson_id: Text
    title: Line
    trigger: Line
    action: Line


class KeepLesson(SkillEntry):
    decision: Literal["keep"]


class SkipLesson(SubmissionFields):
    lesson_id: Text
    decision: Literal["skip"]
    reason: Line


class Submission(SubmissionFields):
    name: Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)]
    description: Line
    decisions: list[KeepLesson | SkipLesson] = Field(min_length=1)

    def check_sources(self, allowed: set[str]) -> None:
        counts = Counter(entry.lesson_id for entry in self.decisions)
        missing = sorted(allowed - counts.keys())
        unknown = sorted(counts.keys() - allowed)
        duplicates = sorted(key for key, count in counts.items() if count > 1)
        if missing or unknown or duplicates:
            raise ValueError(
                "Submit exactly one decision per lesson. "
                f"Missing lesson IDs: {missing}; unknown lesson IDs: {unknown}; duplicate lesson IDs: {duplicates}."
            )


class ReviewIssue(SubmissionFields):
    lesson_ids: list[Text]
    problem: Line
    reason: Line


class Review(SubmissionFields):
    verdict: Literal["approved", "revise"]
    issues: list[ReviewIssue]

    @model_validator(mode="after")
    def check_verdict(self) -> "Review":
        if (self.verdict == "revise") != bool(self.issues):
            raise ValueError("A revise verdict requires issues; an approved verdict requires an empty issue list.")
        return self
