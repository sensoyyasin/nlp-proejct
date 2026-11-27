# Function Calling with Constrained Decoding

We use a small model (**Qwen3-0.6B**) to turn a request into a function call:

```
"What is the sum of 2 and 3?"
        ↓
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

## The idea

The model doesn't answer the question. It only decides which function to call and with what arguments. Computing `5` is the function's job.

Small models are bad at writing JSON, so we don't ask for JSON at all. We ask the model a few small questions instead: *which function? what is `a`? what is `b`?* At every step, only tokens that lead to a valid answer can be picked. Then Python puts the answers together into JSON.

This doesn't make the model smarter. It makes sure the output always has the right **format**. Whether the **content** is right is still up to the model.

## How each answer is limited

| Answer | Allowed tokens | Stops at |
|--------|----------------|----------|
| function name | only tokens that keep it the start of a real name | a full name |
| number | ` ` or ` -`, then digits and one `.` | a newline |
| string | anything except a newline | the closing `"` |

## Results

We ran the 11 test prompts both ways with the same model.

| | Without constraint | With constraint |
|---|---|---|
| Valid JSON | 9/11 | **11/11** |
| Matches the definition | 6/11 | **11/11** |
| Right answer | 9/11 | 9/11 |

Without constraints, all the mistakes were about format: twice the model wrapped its JSON in ```` ```json ```` fences, and three times it wrote `265` where the definition asked for a float.

With constraints, the format was always right, and the two mistakes were about content: it wrote `"Shrek"` instead of `"shrek"`, and `"asterisk"` instead of `"*"`.

## What we learned

**How a model actually writes text.** It never sees words, only token IDs. At each step it gives a score to all ~151k tokens, and we pick one. Small details matter: `' Paris'` and `'Paris'` are different tokens, and special tokens like `<|im_end|>` decode to an empty string, so we have to check their IDs.

**Why the chat format matters.** In plain text the model just keeps going forever. In the chat format it learned to end its answer with `<|im_end|>`. That's the only reason it knows when to stop.

**Tokenization causes surprising bugs.** `' -'` is a single token. When our prompt ended with `b = `, the model had already "used up" the space and dropped the minus sign, so `-4` became `4`. Ending the prompt with `b =` fixed it.

**Small models have biases.** When we asked for a number from 1 to 5, the model picked `1` almost every time, even when it was wrong. Asking for the function's name worked much better, because the name actually means something.

**Every bug needs a test, not a guess.** For each step we printed what the model *wanted* next to what it *got*. That showed us right away whether a mistake came from our constraint or from the model itself.

**Format and correctness are two different problems.** Constrained decoding fully solves the first. The second needs a better prompt, or a better model.

## Run

```bash
python experiments/08_full_call.py "Greet shrek"   # one prompt, every step printed
python experiments/09_all_prompts.py               # all 11 prompts, results table
```

## Next

- Better prompt: copy values exactly (`shrek`, `*`)
- `src/` with pydantic, a CLI and a Makefile
- Faster token masks with numpy (right now ~19 s per prompt)
