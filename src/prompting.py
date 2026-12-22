from typing import Any


def get_functions_description(functions: dict[str, Any]) -> str:
    """Format function names, parameters and descriptions for the prompt."""
    functions_list = []
    for _, fn in functions.items():
        name = fn["name"]
        description = fn["description"]
        params = fn["parameters"]
        param_content = []
        for p_name, p_def in params.items():
            content = p_name + ": " + p_def["type"]
            param_content.append(content)
        parameters = ", ".join(param_content)
        function = name + " (" + parameters + "): " + description
        functions_list.append(function)
    return "\n".join(functions_list)


def prompt_builder(
        functions: dict[str, Any],
        prompt: str,
        fixed_output: str
) -> str:
    """Build the LLM prompt with available functions and a JSON prefix."""
    available_functions = get_functions_description(functions)
    return (
        "You convert user requests into function calls.\n"
        "Numeric parameters must be floating-point numbers (e.g. 2.0, -5.0).\n"
        f"Available functions:\n{available_functions}\n"
        f"User request: {prompt}\n"
        f"Output:\n{fixed_output}"
    )
