import argparse
import json
import sys
try:
    from pydantic import ValidationError
except ImportError as e:
    print(f"Import Error: {e}", file=sys.stderr)
    print("Please run: 'make install' first", file=sys.stderr)
    sys.exit(1)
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
except KeyboardInterrupt:
    print("\nLLM initialization interrupted by user", file=sys.stderr)
    sys.exit(130)
from .generation import generate_function_call
from .number_decoder import get_numeric_tokens
from .string_decoder import get_token_texts, get_allowed_string_tokens
from .data_loader import (
    get_fn_definition,
    get_prompts,
    save_results,
    validate_output
)


def main() -> None:
    """Run the function-calling application."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json"
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json"
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json"
    )
    args = parser.parse_args()

    try:
        functions = get_fn_definition(args.functions_definition)
        if not functions:
            raise ValueError("No function definitions provided")
        prompts = get_prompts(args.input)

        llm = Small_LLM_Model()
        vocab_path = llm.get_path_to_vocab_file()

        with open(vocab_path) as f:
            vocab = json.load(f)

        token_texts = get_token_texts(llm, vocab)
        numeric_tokens = get_numeric_tokens(token_texts)
        allowed_by_delimiter = get_allowed_string_tokens(token_texts)

    except KeyboardInterrupt:
        print("\nInitialization interrupted by user")
        sys.exit(130)
    except json.JSONDecodeError as e:
        print(f"Initialization error: Invalid JSON: {e}")
        sys.exit(1)
    except (OSError, ValueError, ValidationError, RuntimeError) as e:
        print(f"Initialization error: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        results = []
        for prompt in prompts:
            result = generate_function_call(
                llm,
                vocab,
                numeric_tokens,
                token_texts,
                allowed_by_delimiter,
                functions,
                prompt
            )
            results.append(validate_output(result))
        save_results(results, args.output)

    except KeyboardInterrupt:
        print("\nExecution interrupted by user")
        sys.exit(130)
    except json.JSONDecodeError as e:
        print(f"Execution error: Invalid JSON: {e}")
        sys.exit(1)
    except (OSError, ValueError, ValidationError, RuntimeError) as e:
        print(f"Execution error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
