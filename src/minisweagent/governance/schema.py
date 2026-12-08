from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Line = Annotated[Text, Field(pattern=r"^[^\r\n]+$")]
TaskId = Annotated[Text, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")]


class SubmissionFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
