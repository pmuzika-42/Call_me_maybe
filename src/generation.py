import json
import sys
from typing import Any
try:
    from llm_sdk import Small_LLM_Model  # type: ignore
except ImportError as e:
    print(f"LLM SDK import failed: {e}", file=sys.stderr)
    print(
        "Check that the llm_sdk/ directory exists "
        "and run 'make install'.",
        file=sys.stderr
    )
    sys.exit(1)
from .number_decoder import det_allowed_number, process_number_token
from .function_decoder import det_allowed_functions
from .string_decoder import process_string_token
from .prompting import prompt_builder


def select_best_allowed(
    logits: list[float],
    allowed_ids: list[int]
) -> int:
    """Select the allowed token with the highest logit."""
    if not allowed_ids:
        raise ValueError("No allowed tokens")
    return max(allowed_ids, key=lambda i: logits[i])


def generate_number(
        model: Small_LLM_Model,
        context: list[int],
        delimiter_id: int,
        numeric_tokens: dict[int, str],
        token_texts: dict[int, str],
        integer_only: bool
) -> str:
    """Generate a JSON number using constrained decoding."""
    number = ""
    state = "START"
    if integer_only:
        final_states = {"ZERO", "INTEGER"}
        numeric_tokens = {
            token_id: text
            for token_id, text in numeric_tokens.items()
            if "." not in text
        }
    else:
        final_states = {"DECIMAL"}
    for _ in range(20):
        logits = model.get_logits_from_input_ids(context)
        allowed = det_allowed_number(state, numeric_tokens)
        if state in final_states:
            allowed.append(delimiter_id)
        best_token_id = select_best_allowed(logits, allowed)
        next_token = token_texts[best_token_id]
        context.append(best_token_id)
        if best_token_id == delimiter_id:
            return number
        number += next_token
        new_state = process_number_token(state, next_token)
        if new_state is None:
            raise ValueError("Invalid numeric token")
        state = new_state
    if state in final_states:
        context.append(delimiter_id)
        return number
    raise RuntimeError("Number generation exceeded token limit")


def generate_function_name(
        model: Small_LLM_Model,
        fn_names: list[str],
        context: list[int]
) -> str:
    """Select a function name using constrained decoding."""
    tokenized = [model.encode(fn)[0].tolist() for fn in fn_names]
    quote_id = model.encode('"')[0].tolist()[0]
    name: list[int] = []
    max_tokens = max(len(fn) for fn in tokenized)
    for _ in range(max_tokens + 1):
        logits = model.get_logits_from_input_ids(context)
        allowed = det_allowed_functions(name, tokenized)
        if name in tokenized:
            allowed.append(quote_id)
        best_token_id = select_best_allowed(logits, allowed)
        if best_token_id == quote_id:
            function_name: str = model.decode(name)
            return function_name
        name.append(best_token_id)
        context.append(best_token_id)
    if name not in tokenized:
        raise RuntimeError("Function name generation exceeded token limit")
    function_name = model.decode(name)
    return function_name


def generate_string(
    model: Small_LLM_Model,
    context: list[int],
    delimiter_id: int,
    token_texts: dict[int, str],
    allowed_by_delimiter: dict[str, dict[str, list[int]]]
) -> str:
    """Generate a JSON string using a finite state machine."""
    string = ""
    state = "START"
    delimiter = token_texts[delimiter_id]
    for _ in range(40):
        logits = model.get_logits_from_input_ids(context)
        allowed = allowed_by_delimiter[delimiter][state]
        best_token_id = select_best_allowed(logits, allowed)
        next_token = token_texts[best_token_id]
        context.append(best_token_id)
        string += next_token
        new_state = process_string_token(state, next_token, delimiter)
        if new_state is None:
            raise ValueError("Invalid string token")
        if new_state == "END":
            context.append(delimiter_id)
            return string
        if new_state == "END_WITH_DELIMITER":
            return string[:-1]
        state = new_state
    raise RuntimeError("String generation exceeded token limit")


def generate_boolean(
        model: Small_LLM_Model,
        context: list[int],
        token_texts: dict[int, str],
        delimiter_id: int
) -> str:
    """Generate a JSON boolean using constrained decoding."""
    allowed = [
        model.encode(value)[0].tolist()[0]
        for value in ("true", " true", "false", " false")
    ]
    logits = model.get_logits_from_input_ids(context)
    best_token_id = select_best_allowed(logits, allowed)
    token = token_texts[best_token_id]
    context.extend([best_token_id, delimiter_id])
    return token


def generate_function_call(
        model: Small_LLM_Model,
        vocab: dict[str, int],
        numeric_tokens: dict[int, str],
        token_texts: dict[int, str],
        allowed_by_delimiter: dict[str, dict[str, list[int]]],
        functions: dict[str, Any],
        user_prompt: str
) -> str:
    """Generate a JSON function call with typed parameters."""
    escaped_prompt = json.dumps(user_prompt, ensure_ascii=False)
    output_text = '{"prompt": ' + escaped_prompt + ', "name": "'
    prompt = prompt_builder(functions, user_prompt, output_text)
    context = model.encode(prompt)[0].tolist()
    fn_name = generate_function_name(
        model, list(functions.keys()), context
    )
    output_text += fn_name
    parameters_prefix = '", "parameters": {'
    output_text += parameters_prefix
    context.extend(model.encode(parameters_prefix)[0].tolist())

    parameters = functions[fn_name]["parameters"]
    if not parameters:
        output_text += "}"
    for i, (p_name, p_def) in enumerate(parameters.items()):
        delimiter = "}" if i == len(parameters) - 1 else ","
        delimiter_id = vocab[delimiter]
        parameter_prefix = f'{json.dumps(p_name)}:'
        if i > 0:
            parameter_prefix = " " + parameter_prefix
        output_text += parameter_prefix
        context.extend(model.encode(parameter_prefix)[0].tolist())
        p_type = p_def["type"]
        if p_type == "number" or p_type == "integer":
            value = generate_number(
                model,
                context,
                delimiter_id,
                numeric_tokens,
                token_texts,
                p_type == "integer"
            )
        elif p_type == "string":
            value = generate_string(
                model,
                context,
                delimiter_id,
                token_texts,
                allowed_by_delimiter
            )
        elif p_type == "boolean":
            value = generate_boolean(
                model, context, token_texts, delimiter_id
            )
        elif p_type == "null":
            value = " null"
            context.extend(model.encode(value + delimiter)[0].tolist())
        else:
            raise ValueError(f"Unsupported parameter type: {p_type}")
        output_text += value + delimiter
    output_text += "}"
    return output_text
