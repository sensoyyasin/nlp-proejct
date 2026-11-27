"""
Run all test prompts both ways and count what goes wrong.

For each prompt we check three things:
  JSON    can json.loads read the answer?
  schema  right function name, all parameters, right types?
  answer  are the function and the values the ones we expected?

Constrained decoding should always pass JSON and schema.
It can still fail "answer": a wrong value is still valid JSON.

python experiments/09_all_prompts.py
"""

import importlib
import json
import time

# "import 08_full_call" is not valid Python (a name can't start with a
# digit), so we load it by its file name instead.
core = importlib.import_module("08_full_call")
core.VERBOSE = False

GREEN = core.GREEN
RED = core.RED
RESET = core.RESET

ANY = None  # don't check this value: many answers are right (a regex)

tests = [
    ("What is the sum of 2 and 3?",
     "fn_add_numbers", {"a": 2.0, "b": 3.0}),
    ("What is the sum of 265 and 345?",
     "fn_add_numbers", {"a": 265.0, "b": 345.0}),
    ("Greet shrek",
     "fn_greet", {"name": "shrek"}),
    ("Greet john",
     "fn_greet", {"name": "john"}),
    ("Reverse the string 'hello'",
     "fn_reverse_string", {"s": "hello"}),
    ("Reverse the string 'world'",
     "fn_reverse_string", {"s": "world"}),
    ("What is the square root of 16?",
     "fn_get_square_root", {"a": 16.0}),
    ("Calculate the square root of 144",
     "fn_get_square_root", {"a": 144.0}),
    ("Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
     "fn_substitute_string_with_regex",
     {"source_string": "Hello 34 I'm 233 years old",
      "regex": ANY, "replacement": "NUMBERS"}),
    ("Replace all vowels in 'Programming is fun' with asterisks",
     "fn_substitute_string_with_regex",
     {"source_string": "Programming is fun",
      "regex": ANY, "replacement": "*"}),
    ("Substitute the word 'cat' with 'dog' in "
     "'The cat sat on the mat with another cat'",
     "fn_substitute_string_with_regex",
     {"source_string": "The cat sat on the mat with another cat",
      "regex": ANY, "replacement": "dog"}),
]


# Right function and right values? 2 == 2.0 counts as right here:
# types are the schema check's job, not this one.
def answer_ok(call: object, want_name: str, want_params: dict) -> bool:
    if not isinstance(call, dict) or call.get("name") != want_name:
        return False
    got = call.get("parameters")
    if not isinstance(got, dict):
        return False
    for key in want_params:
        if want_params[key] is ANY:
            continue
        if got.get(key) != want_params[key]:
            return False
    return True


# Green check or red cross.
def mark(ok: bool) -> str:
    if ok:
        return f"{GREEN}   ok   {RESET}"
    return f"{RED}  fail  {RESET}"


counts = {
    "without JSON": 0,
    "without schema": 0,
    "without answer": 0,
    "with JSON": 0,
    "with schema": 0,
    "with answer": 0,
}
start = time.time()

print(f"{'':<48}{'---- without ----':^24} | {'----- with -----':^24}")
print(f"{'prompt':<48}{'JSON':^8}{'schema':^8}{'answer':^8} | "
      f"{'JSON':^8}{'schema':^8}{'answer':^8}")

for question, want_name, want_params in tests:
    # without constraint: the model wrote JSON text, we try to read it
    raw = core.call_without_constraint(question)
    try:
        free = json.loads(raw)
        free_json = True
    except json.JSONDecodeError:
        free = None
        free_json = False
    free_schema = free_json and core.check_call(free) == []
    free_answer = free_json and answer_ok(free, want_name, want_params)

    # with constraint: Python built the dict, so it is always JSON
    try:
        result = core.call_with_constraint(question)
        with_json = True
    except Exception as error:  # keep going if one prompt breaks
        result = {"error": str(error)}
        with_json = False
    with_schema = with_json and core.check_call(result) == []
    with_answer = with_json and answer_ok(result, want_name, want_params)

    short = question if len(question) <= 46 else question[:43] + "..."
    print(f"{short:<48}{mark(free_json)}{mark(free_schema)}"
          f"{mark(free_answer)} | {mark(with_json)}{mark(with_schema)}"
          f"{mark(with_answer)}")

    # When something fails, show what each side actually gave.
    if not (free_answer and with_answer):
        print(f"    without: {raw!r}")
        print(f"    with:    {json.dumps(result)}")

    counts["without JSON"] += free_json
    counts["without schema"] += free_schema
    counts["without answer"] += free_answer
    counts["with JSON"] += with_json
    counts["with schema"] += with_schema
    counts["with answer"] += with_answer

seconds = time.time() - start

print("\n=== totals ===")
for label in counts:
    print(f"{label:<16} {counts[label]}/{len(tests)}")
print(f"\ntime: {seconds:.0f} s for {len(tests)} prompts "
      f"({seconds / len(tests):.1f} s each)")
