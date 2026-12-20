"""One student-facing policy, with an optional Roman Urdu translation."""

from pydantic import BaseModel, ConfigDict, Field


class PolicyDraft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=120, pattern=r"^[^\r\n]+$")
    content: str = Field(min_length=1, max_length=1500)
    roman_urdu: str = Field(default="", max_length=1500)


class PolicyUpdate(PolicyDraft):
    revision: int = Field(ge=0)


class Policy(PolicyUpdate):
    id: str

    def answer(self, language: str) -> str:
        if language == "roman_urdu" and self.roman_urdu:
            return self.roman_urdu
        return f"{self.title}\n{self.content}"
