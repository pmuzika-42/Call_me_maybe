import sys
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


def next_state_string(
        state: str,
        char: str,
        delimiter: str
) -> str | None:
    """Return the next FSM state for a string character."""
    escape_char = '"\\/bfnrt'
    if len(char) != 1:
        return None
    if state == "START":
        if char == '"':
            return "STRING"
        elif char == " ":
            return "LEADING_SPACE"
        else:
            return None
    if state == "LEADING_SPACE":
        if char == '"':
            return "STRING"
        else:
            return None
    if state == "STRING":
        if char == '"':
            return "END"
        elif char == "\\":
            return "ESCAPE"
        elif ord(char) >= 32:
            return "STRING"
    elif state == "ESCAPE":
        if char in escape_char:
            return "STRING"
        else:
            return None
    elif state == "END":
        if char == delimiter:
            return "END_WITH_DELIMITER"
        return None
    elif state == "END_WITH_DELIMITER":
        return None
    return None


def process_string_token(
        state: str,
        token: str,
        delimiter: str
) -> str | None:
    """Validate a string token and return the resulting FSM state."""
    if not token:
        return None
    for c in token:
        new_state = next_state_string(state, c, delimiter)
        if new_state is None:
            return None
        state = new_state
    return state


def det_allowed_string(
    state: str,
    token_texts: dict[int, str],
    delimiter: str
) -> list[int]:
    """Return token IDs allowed in the current string state."""
    allowed = []
    for token_id, token in token_texts.items():
        if process_string_token(state, token, delimiter) is not None:
            allowed.append(token_id)
    return allowed


def get_token_texts(
    model: Small_LLM_Model,
    vocab: dict[str, int]
) -> dict[int, str]:
    """Build a dictionary mapping token IDs to decoded strings."""
    token_texts = {}
    for token, token_id in vocab.items():
        if token.startswith("<|") or token.endswith("|>"):
            continue
        decoded = model.decode([token_id])
        if decoded == "" or "\ufffd" in decoded:
            continue
        token_texts[token_id] = decoded
    return token_texts


def get_allowed_string_tokens(
    token_texts: dict[int, str]
) -> dict[str, dict[str, list[int]]]:
    """Precompute allowed string tokens for each state and delimiter."""
    allowed_by_delimiter = {}
    delimiters = [",", "}"]
    states = ["START", "LEADING_SPACE", "STRING", "ESCAPE"]
    for delimiter in delimiters:
        allowed_by_state = {}
        for state in states:
            allowed = det_allowed_string(state, token_texts, delimiter)
            allowed_by_state[state] = allowed
        allowed_by_delimiter[delimiter] = allowed_by_state
    return allowed_by_delimiter
