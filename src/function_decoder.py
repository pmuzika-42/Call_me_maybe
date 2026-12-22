def det_allowed_functions(
    name: list[int],
    tokenized_fn: list[list[int]]
) -> list[int]:
    """Return allowed next tokens for function-name generation."""
    allowed = []
    for fn in tokenized_fn:
        if fn[:len(name)] == name and len(fn) > len(name):
            allowed.append(fn[len(name)])
    return allowed
