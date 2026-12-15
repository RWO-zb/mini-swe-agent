from typing import Literal

from pydantic import Field

from minisweagent.governance.schema import Line, SubmissionFields, Text


class Skill(SubmissionFields):
    title: Line
    trigger: Line
    action: Line
    boundaries: list[Line] = Field(default_factory=list)


class Finding(SubmissionFields):
    skill_id: str
    usage: Literal["applied", "read_only", "missed", "independent", "unclear"]
    impact: Literal["positive", "negative", "limited", "neutral", "uncertain"]
    issue: Literal["trigger", "action", "boundaries", "none"]
    before_actions: list[int]
    after_actions: list[int]
    observation: Text
    mechanism: Text
    improvement: str


class Comparison(SubmissionFields):
    findings: list[Finding]


class Revision(Skill):
    skill_id: str
    decision: Literal["keep", "rewrite_trigger", "rewrite_action", "rewrite_boundaries", "rewrite"]
    evidence_ids: list[str]
    reason: Text


class Rejection(SubmissionFields):
    skill_id: str
    reason: Text
    evidence_ids: list[str]


class Review(SubmissionFields):
    rejected: list[Rejection]


class ReadOutput(SubmissionFields):
    side: Literal["before", "after"]
    action_id: int
