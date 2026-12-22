import sys
try:
    from pydantic import BaseModel, ConfigDict
except ImportError as e:
    print(f"Import Error: {e}", file=sys.stderr)
    print("Please run: 'make install' first", file=sys.stderr)
    sys.exit(1)
from enum import Enum


class ParameterType(str, Enum):
    """Define supported parameter types."""
    STRING = "string"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    NULL = "null"


class Parameter(BaseModel):
    """Define a function parameter."""
    type: ParameterType


class Function(BaseModel):
    """Define a function and its schema."""
    name: str
    description: str
    parameters: dict[str, Parameter]
    returns: Parameter


class Prompt(BaseModel):
    """Define a user request."""
    prompt: str


class FunctionCallResult(BaseModel):
    """Define the expected function call output structure."""
    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, object]
