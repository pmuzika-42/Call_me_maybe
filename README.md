*This project has been created as part of the 42 curriculum by pmuzika.*

# Call Me Maybe

## Description

Call Me Maybe is a Python project that explores **function calling with Large Language Models (LLMs)** using constrained decoding.

Given a natural language request and a collection of available function definitions, the program uses a small language model, **Qwen3-0.6B**, to select the most appropriate function and extract its arguments.

The main challenge is to combine the language model's ability to select functions and generate parameter values with **constrained decoding**, which restricts the allowed tokens at each step and enforces valid JSON structure and parameter types.

## Instructions

### Installation

Requires Python 3.10+ and uv.

```bash
uv sync
```

### Execution

Run with default paths:

```bash
uv run python -m src
```

Or specify custom paths:

```bash
uv run python -m src \
    --functions_definition path/to/functions.json \
    --input path/to/prompts.json \
    --output path/to/results.json
```

Default input files are located in data/input/, and results are saved to data/output/function_calls.json.

## Algorithm Explanation

The program implements **constrained decoding** using Qwen3-0.6B through the provided `llm_sdk`.

For each request:

1. **Function selection:** Available function names are tokenized. Only tokens matching valid function-name prefixes are allowed.
2. **JSON construction and coalescence:** Fixed JSON fragments are tokenized and added directly to the model context, together with the generated tokens. This avoids unnecessary inference while preserving the complete generation context.
3. **Parameter generation:** Finite State Machines (FSMs) restrict the allowed tokens according to each parameter's type (`number`, `string`, `boolean` or `null`).
4. **Token selection:** Greedy decoding selects the highest-scoring token among the allowed candidates.

## Design Decisions

- **FSM-based decoding:** Enforces JSON syntax and parameter types.
- **Type-specific decoders:** Separate decoding logic for strings, numbers, integers and booleans, enforcing the constraints of each parameter type.
- **Coalescence:** Combines fixed JSON fragments with model-generated tokens in the same context, reducing inference calls while maintaining contextual consistency.
- **Greedy selection:** Provides simple and deterministic token selection.
- **Python over NumPy:** Benchmarks showed no consistent performance advantage from NumPy for token selection. NumPy remains installed as required by the project subject.
- **Flexible JSON prefixes:** Some spaces and opening quotes were deliberately removed from fixed JSON fragments, allowing Qwen to select tokens that include these characters. The FSMs were adapted to accept the resulting valid alternatives, improving number and string generation.
- **Linting scope:** Flake8 and mypy checks are restricted to `src/`, which contains my implementation. The provided `llm_sdk/` is included as required by the project but excluded from linting, as it is external code that I should not modify.

## Challenges Faced

- **Tokenization and string termination:** Tokens may contain several characters, including whitespace, quotation marks and JSON delimiters. Initially, fixing too many characters in the JSON output restricted the model's token choices and caused incorrect generations. Allowing Qwen to generate optional leading spaces and string opening quotes improved accuracy, while the FSMs continued to enforce valid syntax and termination.

- **Numeric generation:** Designing a number FSM required handling signs, leading zeros, decimal points and valid termination states. Supporting both numbers and integers introduced additional constraints to distinguish floating-point values from integer values.

- **Function-name selection:** In cases where one function name is a prefix of another, Qwen sometimes favors the longer name even when the shorter one is appropriate. Allowing both termination and continuation did not completely solve this issue.

- **Prompt engineering:** Small changes to the instructions significantly affected argument extraction. A shorter prompt improved string handling and regular expression generation. However, retaining a specific instruction for floating-point numbers was necessary to avoid excessively long numeric outputs.

- **Semantic accuracy:** Constrained decoding guarantees structural restrictions, but not correct argument extraction. For example, the model occasionally generates valid regular expressions that do not exactly match the user's intended substitution.

- **Performance and memory:** Running Qwen on limited hardware required controlling memory consumption and reducing unnecessary computations.

## Testing Strategy

The implementation was tested progressively, from individual decoders to complete function calls.

Tests covered function selection, numeric and string arguments, booleans, mixed parameter types, JSON validation and shared function-name prefixes.

Additional tests included empty strings, Unicode characters, escaped quotes, backslashes, very small and large numbers, and ambiguous requests.

The final prompt configuration successfully handled all 11 original test prompts. Additional tests produced 14/15 correct string arguments, 10/10 correct numeric results and 10/10 correct special-string results.

Ambiguous or contradictory requests were evaluated separately, as they do not always have a uniquely correct output.

## Performance Analysis

| Metric | Result |
|---|---|
| Original test prompts | 11 |
| Parseable JSON results | 11/11 |
| Semantically correct results | 11/11 |
| Total execution time | 157.34 seconds |
| Model | Qwen3-0.6B |

The final implementation processed the 11 original test prompts in **157.34 seconds (2 minutes and 37 seconds)** in a CPU-based environment, below the project's five-minute target for this test set.

## Current Limitations

The current implementation focuses on function calls with primitive parameter types.

Complex nested objects and arrays are not claimed as supported in this version.

Although the decoder restricts output syntax, semantic errors may still occur when the model chooses an incorrect function or argument value. For example, a generated regular expression may be valid JSON but fail to match the intended pattern.

Performance and accuracy may also vary depending on the available function definitions, prompts and execution hardware.

## Example Usage

Given a request:

```json
[
    {
        "prompt": "Greet Alice"
    }
]
```

And a function definition specifying `fn_greet` with a string parameter named `name`, an example output is:

```json
[
    {
        "prompt": "Greet Alice",
        "name": "fn_greet",
        "parameters": {
            "name": "Alice"
        }
    }
]
```

The output contains exactly three keys for each function call: `prompt`, `name` and `parameters`.

## Resources

- [W3Schools Python Tutorial](https://www.w3schools.com/python/default.asp)
- [YouTube tutorial on argparse](https://www.youtube.com/watch?v=88pl8TuuKz0)
- [YouTube tutorial on the json module](https://youtu.be/4rmBOxn0PdI?si=idsQfUv7yV5bN6eM)
- [Deep Dive into LLMs — YouTube](https://www.youtube.com/watch?v=7xTGNNLPyMI)
- [Don't Fine-Tune, Decode: Syntax Error-Free Tool Use via Constrained Decoding](https://arxiv.org/abs/2310.07075)
- [Controlling Your LLM: Deep Dive into Constrained Generation](https://medium.com/@docherty/controlling-your-llm-deep-dive-into-constrained-generation-1e561c736a20)
- [uv documentation](https://docs.astral.sh/uv/)
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B)

### AI Usage

ChatGPT was used as a learning assistant to understand tokenization, logits, constrained decoding and finite state machines. It was also used to discuss implementation strategies, review and debug code, compare optimization approaches, and assist with dependency management and documentation.
