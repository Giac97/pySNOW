"""Declarative description of input-file keys, used to build the pages of the input generators."""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Field:
    name: str
    kind: str                        # 'float', 'int', 'bool', 'choice', 'str'
    default: Any                     # value proposed by the GUI
    code_default: Any = None         # default of the simulation code: the key can be omitted when equal
    choices: list = field(default_factory=list)
    always: bool = False             # always written
    when: Optional[Callable] = None  # only written when when(all_values) is True
    tooltip: str = ""
    minimum: float = None
    maximum: float = None
    label: str = None                # text shown in the GUI (default: name)

    def omitted(self, value) -> bool:
        """Whether the key can be left out of the input because it has the code's default value."""
        if self.always:
            return False
        return value == self.code_default or (self.kind == "str" and value == "")


def defaults(fields) -> dict:
    return {f.name: f.default for f in fields}
