import json
import sys
try:
    from pydantic import TypeAdapter
except ImportError as e:
    print(f"Import Error: {e}", file=sys.stderr)
    print("Please run: 'make install' first", file=sys.stderr)
    sys.exit(1)
from .models import Function, Prompt, FunctionCallResult
from pathlib import Path
from typing import Any


def get_fn_definition(filename: str) -> dict[str, dict[str, Any]]:
    """Load and validate function definitions from a JSON file."""
    with open(filename, encoding="utf-8") as f:
        data = json.load(f)
    validated_functions = TypeAdapter(
        list[Function]
    ).validate_python(data)

    functions = {}
    for fn in validated_functions:
        if fn.name in functions:
            raise ValueError(f"Duplicate function name: {fn.name}")
        functions[fn.name] = fn.model_dump(mode="json")
    return functions


def get_prompts(filename: str) -> list[str]:
    """Load and validate user prompts from a JSON file."""
    with open(filename, encoding="utf-8") as f:
        data = json.load(f)
    validated_prompts = TypeAdapter(
        list[Prompt]
    ).validate_python(data)
    return [p.prompt for p in validated_prompts]


def save_results(results: list[dict[str, object]], output_path: str) -> None:
    """Save function call results to a JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def validate_output(result: str) -> dict[str, object]:
    """Validate a generated JSON function call against the schema."""
    validated = FunctionCallResult.model_validate_json(result)
    return validated.model_dump()
