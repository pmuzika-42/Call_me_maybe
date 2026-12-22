def next_state_number(state: str, char: str) -> str | None:
    """Return the next FSM state for a numeric character."""
    if len(char) != 1:
        return None
    if state == "START":
        if char in " \t\n\r":
            return "LEADING_SPACE"
        if char == "-":
            return "SIGN"
        elif char == "0":
            return "ZERO"
        elif char.isascii() and char.isdigit():
            return "INTEGER"
        else:
            return None
    if state == "LEADING_SPACE":
        if char == "-":
            return "SIGN"
        elif char == "0":
            return "ZERO"
        elif char.isascii() and char.isdigit():
            return "INTEGER"
        else:
            return None
    elif state == "SIGN":
        if char.isascii() and char.isdigit() and char != "0":
            return "INTEGER"
        elif char == "0":
            return "ZERO"
        else:
            return None
    elif state == "ZERO":
        if char == ".":
            return "DOT"
        else:
            return None
    elif state == "DOT":
        if char.isascii() and char.isdigit():
            return "DECIMAL"
        else:
            return None
    elif state == "INTEGER":
        if char.isascii() and char.isdigit():
            return "INTEGER"
        elif char == ".":
            return "DOT"
        else:
            return None
    elif state == "DECIMAL":
        if char.isascii() and char.isdigit():
            return "DECIMAL"
        else:
            return None
    return None


def process_number_token(state: str, token: str) -> str | None:
    """Validate a numeric token and return the resulting FSM state."""
    if not token or not state:
        return None
    for c in token:
        if state == "START" and c in " \t\n\r":
            state = "LEADING_SPACE"
        else:
            new_state = next_state_number(state, c)
            if new_state is None:
                return None
            state = new_state
    return state


def det_allowed_number(
    state: str,
    token_texts: dict[int, str]
) -> list[int]:
    """Return token IDs allowed in the current numeric state."""
    allowed = []
    for token_id, token in token_texts.items():
        if process_number_token(state, token) is not None:
            allowed.append(token_id)
    return allowed


def get_numeric_tokens(token_texts: dict[int, str]) -> dict[int, str]:
    """Extract tokens containing only valid numeric characters.
    Includes digits, minus signs, decimal points and whitespace.
    """
    numeric_chars = "0123456789-. \t\n\r"
    numeric_tokens = {}
    for token_id, text in token_texts.items():
        if text == "":
            continue
        if all(c in numeric_chars for c in text):
            numeric_tokens[token_id] = text
    return numeric_tokens
