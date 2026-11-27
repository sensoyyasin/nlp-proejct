"""
One question, two ways, with every step printed.

Without constraint: the model writes the whole JSON itself.
With constraint: the model only answers small questions
(which function? what is each parameter?) and Python writes the JSON.

Both results are checked against the function definitions: right
name, no missing or extra parameters, and every value has its type.

Usage:
    python experiments/08_full_call.py "What is the sum of 265 and 345?"
"""

import quiet  # noqa: F401  (must come before llm_sdk)
import json
import sys
from llm_sdk import Small_LLM_Model

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

VERBOSE = True  # CHANGED: print every step; 09 turns this off


# setup

model = Small_LLM_Model()

with open("data/input/functions_definition.json") as f:
    functions = json.load(f)

IM_END_ID = 151645
FIRST_SPECIAL_ID = 151643  # ids from here on are special tokens
DIGIT_IDS = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]  # '0'..'9'
DOT_ID = 13  # '.'

# A number after "=" starts with ' ' (positive) or ' -' (negative).
SPACE_ID = model.encode(" ")[0].tolist()[0]
SPACE_MINUS_ID = model.encode(" -")[0].tolist()[0]

# table[token_id] = text, decoded once.
TABLE = []
for token_id in range(len(model.get_logits_from_input_ids([0]))):
    TABLE.append(model.decode([token_id]))

# Stop tokens: <|im_end|> and every token made only of spaces/newlines.
STOP_IDS = [IM_END_ID]
for token_id in range(len(TABLE)):
    if "\n" in TABLE[token_id] and TABLE[token_id].strip() == "":
        STOP_IDS.append(token_id)

# Tokens a string value may use: no newline, no special tokens.
STRING_IDS = []
for token_id in range(FIRST_SPECIAL_ID):
    if TABLE[token_id] != "" and "\n" not in TABLE[token_id]:
        STRING_IDS.append(token_id)


# helpers

# Qwen chat format with thinking off. `prefill` starts the answer.
def chat(system: str, user: str, prefill: str = "") -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        f"{prefill}"
    )


# fn_add_numbers(a: float, b: float)
def signature(fn: dict) -> str:
    params = []
    for name in fn["parameters"]:
        params.append(f"{name}: {fn['parameters'][name]['type']}")
    return f"{fn['name']}({', '.join(params)})"


# The definition with this name, or None.
def find_function(name: object) -> dict | None:
    for fn in functions:
        if fn["name"] == name:
            return fn
    return None


# Highest score among the allowed tokens only.
def best_of(logits: list[float], allowed: list[int]) -> int:
    best_id = allowed[0]
    for token_id in allowed:
        if logits[token_id] > logits[best_id]:
            best_id = token_id
    return best_id


# Highest score over the whole vocabulary: what the model wants.
def best_of_all(logits: list[float]) -> int:
    return max(range(len(logits)), key=lambda i: logits[i])


# One line per step: green if the model got what it wanted.
def show_step(step: int, wanted_id: int, got_id: int) -> None:
    if not VERBOSE:  # CHANGED
        return
    color = GREEN if wanted_id == got_id else RED
    print(f"  {color}step {step}: wanted {TABLE[wanted_id]!r:<12} "
          f"got {TABLE[got_id]!r}{RESET}")


# schema check

# Does the Python value match the type written in the definition?
def type_ok(value: object, expected: str) -> bool:
    if expected in ["float", "number"]:
        return isinstance(value, float)
    if expected == "integer":
        # bool is a subclass of int in Python, so rule it out
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    return False


# a = 265      got int    wants float   (red if they don't match)
def show_params(params: dict, fn: dict) -> None:
    print(f"   signature: {signature(fn)}")
    for name in params:
        value = params[name]
        got = type(value).__name__
        wants = fn["parameters"].get(name, {}).get("type", "nothing")
        color = GREEN if type_ok(value, wants) else RED
        print(f"   {color}{name} = {value!r:<12} got {got:<6} "
              f"wants {wants}{RESET}")


# Every way `call` breaks the definitions. Empty list = all good.
def check_call(call: object) -> list[str]:
    if not isinstance(call, dict):
        return ["the answer is not a JSON object"]

    fn = find_function(call.get("name"))
    if fn is None:
        return [f"unknown function {call.get('name')!r}"]

    params = call.get("parameters")
    if not isinstance(params, dict):
        return ["'parameters' is missing or not an object"]

    problems = []
    for name in fn["parameters"]:
        expected = fn["parameters"][name]["type"]
        if name not in params:
            problems.append(f"missing parameter {name!r}")
        elif not type_ok(params[name], expected):
            value = params[name]
            problems.append(f"{name}: expected {expected}, "
                            f"got {type(value).__name__} ({value!r})")
    for name in params:
        if name not in fn["parameters"]:
            problems.append(f"extra parameter {name!r}")
    return problems


# Print the check result in green or red.
def show_check(call: object) -> None:
    problems = check_call(call)
    if problems == []:
        print(f"{GREEN}-> matches the definition{RESET}")
    for problem in problems:
        print(f"{RED}-> {problem}{RESET}")


# without constraint

# The model writes the whole JSON; any token is allowed.
def call_without_constraint(question: str) -> str:
    lines = []
    for fn in functions:
        lines.append(f"- {signature(fn)}: {fn['description']}")
    system = (
        "You turn the user's request into a function call.\n"
        "Functions:\n" + "\n".join(lines) + "\n"
        "Answer with JSON only, like: "
        '{"name": "fn_name", "parameters": {"x": 1.0}}'
    )

    ids = model.encode(chat(system, question))[0].tolist()
    generated = []
    for _ in range(60):
        logits = model.get_logits_from_input_ids(ids)
        token_id = best_of_all(logits)
        if token_id == IM_END_ID:
            break
        ids.append(token_id)
        generated.append(token_id)
    return model.decode(generated)


# with constraint

# True if some function name starts with `text`.
def is_name_prefix(text: str, names: list[str]) -> bool:
    for name in names:
        if name.startswith(text):
            return True
    return False


# The model writes the function name. Only tokens that keep the text
# the start of a real name are allowed, so it can't invent one.
def choose_function(question: str) -> dict:
    names = []
    lines = []
    for fn in functions:
        names.append(fn["name"])
        lines.append(f"- {fn['name']}: {fn['description']}")
    system = (
        "You pick the function that handles the user's request.\n"
        "Functions:\n" + "\n".join(lines) + "\n"
        "Answer with the function name only."
    )

    ids = model.encode(chat(system, question))[0].tolist()
    text = ""
    if VERBOSE:  # CHANGED
        print("function name:")
    for step in range(1, 30):
        if text in names:
            break
        logits = model.get_logits_from_input_ids(ids)
        allowed = []
        for token_id in range(FIRST_SPECIAL_ID):
            piece = TABLE[token_id]
            if piece != "" and is_name_prefix(text + piece, names):
                allowed.append(token_id)
        token_id = best_of(logits, allowed)
        show_step(step, best_of_all(logits), token_id)
        ids.append(token_id)
        text += TABLE[token_id]

    fn = find_function(text)
    if fn is None:
        raise ValueError(f"no function named {text!r}")
    return fn


# Tokens that keep `text` on its way to a valid number.
# Integers use allow_dot=False.
def allowed_number_ids(text: str, allow_dot: bool) -> list[int]:
    if text == "":
        return [SPACE_ID, SPACE_MINUS_ID]
    allowed = list(DIGIT_IDS)
    has_digit = text.strip() not in ["", "-"]
    if allow_dot and has_digit and "." not in text:
        allowed.append(DOT_ID)
    if has_digit and not text.endswith("."):
        allowed.extend(STOP_IDS)
    return allowed


# Digits until the model ends the line.
def generate_number(prompt: str, allow_dot: bool) -> str:
    ids = model.encode(prompt)[0].tolist()
    text = ""
    for step in range(1, 21):
        logits = model.get_logits_from_input_ids(ids)
        token_id = best_of(logits, allowed_number_ids(text, allow_dot))
        show_step(step, best_of_all(logits), token_id)
        if token_id in STOP_IDS:
            break
        ids.append(token_id)
        text += TABLE[token_id]
    return text


# Any text until the model closes the quote we opened in the prefill.
def generate_string(prompt: str) -> str:
    ids = model.encode(prompt)[0].tolist()
    text = ""
    for step in range(1, 51):
        logits = model.get_logits_from_input_ids(ids)
        token_id = best_of(logits, STRING_IDS)
        show_step(step, best_of_all(logits), token_id)
        piece = TABLE[token_id]
        if '"' in piece:
            text += piece.split('"')[0]  # keep what comes before the quote
            break
        ids.append(token_id)
        text += piece
    return text


# Pick the function, then ask for each parameter one by one.
def call_with_constraint(question: str) -> dict:
    fn = choose_function(question)
    system = (
        f"The function is {signature(fn)}.\n"
        f"{fn['description']}\n"
        "Give the value of each parameter."
    )

    params = {}
    prefill = ""  # grows, so each parameter sees the ones before
    for name in fn["parameters"]:
        param_type = fn["parameters"][name]["type"]
        if VERBOSE:  # CHANGED
            print(f"\n{name} ({param_type}):")
        if param_type in ["number", "float"]:
            prefill += f"{name} ="  # no space: the model writes ' ' or ' -'
            text = generate_number(chat(system, question, prefill), True)
            prefill += f"{text}\n"
            params[name] = float(text)
        elif param_type == "integer":
            prefill += f"{name} ="
            text = generate_number(chat(system, question, prefill), False)
            prefill += f"{text}\n"
            params[name] = int(text)
        elif param_type == "string":
            prefill += f'{name} = "'
            text = generate_string(chat(system, question, prefill))
            prefill += f'{text}"\n'
            params[name] = text
        else:
            raise NotImplementedError(f"type {param_type!r} is not done yet")

    return {"name": fn["name"], "parameters": params}


# run (CHANGED: only when this file is started directly, not on import)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = sys.argv[1]
    else:
        question = "What is the sum of 265 and 345?"

    print(f"=== {question} ===")

    print("\n--- Without constraint ---")
    raw = call_without_constraint(question)
    print(f"model wrote: {raw!r}")
    try:
        parsed = json.loads(raw)
        print(f"{GREEN}-> valid JSON{RESET}")
        if isinstance(parsed, dict):
            fn = find_function(parsed.get("name"))
            params = parsed.get("parameters")
            if fn is not None and isinstance(params, dict):
                show_params(params, fn)
        show_check(parsed)
    except json.JSONDecodeError as error:
        print(f"{RED}-> invalid JSON: {error}{RESET}")

    print("\n--- With constraint ---")
    result = call_with_constraint(question)
    final = {"prompt": question}
    final.update(result)
    print(f"\n{GREEN}-> {json.dumps(final)}{RESET}")
    show_params(result["parameters"], find_function(result["name"]))
    show_check(result)
