"""
Look at the two input files before writing more code.

functions_definition.json tells us which parameters each function has
and what type they are. function_calling_tests.json has the questions
we will run. No model here, just reading.
"""

import json

GREEN = "\033[92m"
RESET = "\033[0m"

with open("data/input/functions_definition.json") as f:
    functions = json.load(f)

print(f"{GREEN}--- functions_definition.json ---{RESET}")
for fn in functions:
    print(json.dumps(fn, indent=2))

with open("data/input/function_calling_tests.json") as f:
    tests = json.load(f)

print(f"\n{GREEN}--- function_calling_tests.json ({len(tests)} prompts) ---{RESET}")
for test in tests:
    print(test)
