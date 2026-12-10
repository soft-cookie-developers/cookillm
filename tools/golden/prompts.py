"""The golden prompts, built the same way for any model from its own tokenizer.

Two sets. "golden" is the eight of milestone 1: four short prompts, two of about 4k tokens and two
of about 16k. "extended" adds forty short prompts and eight of about 1k tokens, so the logprob
quantiles rest on tens of thousands of values instead of a few thousand. The long and medium ones
ask for a summary of a vLLM source file, read from an installed vllm package, so every prompt can
be rebuilt from a tokenizer and that package alone.

A tokenizer here is anything with three methods:
  encode(text) -> ids, with no special tokens added
  decode(ids) -> text
  chat_ids(text) -> ids of a one-turn user chat with the generation prompt, reasoning off
"""

from pathlib import Path

SHORT = [
    ("raw_capital", None, "The capital of France is"),
    ("chat_linked_list", "Write a C++ function that reverses a singly linked list in place.", None),
    ("chat_threads", "Explain the difference between a process and a thread in three sentences.", None),
    ("chat_arithmetic", "What is 17 multiplied by 23? Show the steps.", None),
]

# The extended set's short prompts: chat requests across code, math, science, writing and
# everyday reasoning, and raw text to continue.
EXTRA_SHORT = [
    ("chat_binary_search", "Write a Python function for binary search over a sorted list.", None),
    ("chat_tcp_udp", "Compare TCP and UDP in a short paragraph.", None),
    ("chat_prime_check", "Is 221 a prime number? Explain how you decide.", None),
    ("chat_photosynthesis", "Describe photosynthesis for a ten-year-old.", None),
    ("chat_haiku_autumn", "Write a haiku about autumn rain.", None),
    ("chat_sql_join", "Explain the difference between an inner join and a left join in SQL.", None),
    ("chat_recursion", "What is recursion? Give a small example in C.", None),
    ("chat_percent", "A jacket costs 80 dollars and is discounted by 15 percent. What is the new price?",
     None),
    ("chat_git_rebase", "When should I use git rebase instead of git merge?", None),
    ("chat_email_meeting", "Write a short email asking a colleague to move our meeting to Thursday.",
     None),
    ("chat_big_o", "What is the time complexity of merge sort, and why?", None),
    ("chat_rust_ownership", "Explain ownership and borrowing in Rust in a few sentences.", None),
    ("chat_moon_phases", "Why does the Moon have phases?", None),
    ("chat_fizzbuzz", "Write FizzBuzz in JavaScript.", None),
    ("chat_train_speed", "A train travels 240 km in 3 hours. What is its average speed in m/s?", None),
    ("chat_list_vs_tuple", "What is the difference between a list and a tuple in Python?", None),
    ("chat_vaccines", "How do vaccines train the immune system?", None),
    ("chat_regex_email", "Write a regular expression that matches simple email addresses.", None),
    ("chat_story_robot", "Tell a four-sentence story about a robot learning to paint.", None),
    ("chat_http_status", "What do HTTP status codes 301, 404 and 503 mean?", None),
    ("chat_derivative", "What is the derivative of x^3 * sin(x)?", None),
    ("chat_mutex", "What is a mutex and when do you need one?", None),
    ("chat_water_cycle", "Summarize the water cycle in three steps.", None),
    ("chat_cpp_virtual", "Why does a C++ base class need a virtual destructor?", None),
    ("chat_fibonacci", "List the first twelve Fibonacci numbers.", None),
    ("chat_dns", "What happens when I type a web address into a browser and press enter?", None),
    ("chat_shopping_plan", "Plan a vegetarian dinner for four people with a shopping list.", None),
    ("chat_matrix_mult", "Multiply the matrices [[1, 2], [3, 4]] and [[5, 6], [7, 8]].", None),
    ("chat_gradient_descent", "Explain gradient descent in plain words.", None),
    ("chat_bash_find", "Write a bash command that finds all .log files larger than 10 MB.", None),
    ("chat_inflation", "What causes inflation?", None),
    ("chat_probability_dice", "What is the probability of rolling two sixes with two dice?", None),
    ("raw_python_def", None, "def quicksort(items):\n    "),
    ("raw_once_upon", None, "Once upon a time, in a village at the edge of a forest,"),
    ("raw_recipe", None, "To make a simple loaf of bread, you will need"),
    ("raw_physics", None, "Newton's second law states that"),
    ("raw_json", None, '{"name": "Ada", "languages": ['),
    ("raw_history", None, "The Industrial Revolution began in Britain because"),
    ("raw_cpp_main", None, "#include <iostream>\n\nint main() {\n"),
    ("raw_list", None, "Three reasons to learn a second language:\n1."),
]

# (name, source file under the vllm package, prompt length in tokens)
MEDIUM = [
    ("summary_1k_request", "v1/request.py", 1024),
    ("summary_1k_outputs", "v1/outputs.py", 1024),
    ("summary_1k_utils", "v1/utils.py", 1024),
    ("summary_1k_serial_utils", "v1/serial_utils.py", 1024),
    ("summary_1k_kv_cache_interface", "v1/kv_cache_interface.py", 1024),
    ("summary_1k_cudagraph_dispatcher", "v1/cudagraph_dispatcher.py", 1024),
    ("summary_1k_sampler", "v1/sample/sampler.py", 1024),
    ("summary_1k_sampling_params", "sampling_params.py", 1024),
]

LONG = [
    ("summary_4k_core", "v1/engine/core.py", 4096),
    ("summary_4k_qwen3_5", "model_executor/models/qwen3_5.py", 4096),
    ("summary_16k_scheduler", "v1/core/sched/scheduler.py", 16384),
    ("summary_16k_model_runner", "v1/worker/gpu_model_runner.py", 16384),
]

INSTRUCTION = "Summarize what the following Python module does.\n\n"


def long_prompt_ids(tokenizer, source, target):
    """The chat prompt holding as much of the source's start as fits in target tokens."""
    overhead = len(tokenizer.chat_ids(INSTRUCTION))
    content = tokenizer.encode(source)
    keep = target - overhead
    # Decoding a cut and encoding it again can shift a token at the edge; shrink until it fits.
    while True:
        ids = tokenizer.chat_ids(INSTRUCTION + tokenizer.decode(content[:keep]))
        if len(ids) <= target:
            return ids
        keep -= len(ids) - target


SETS = ("golden", "extended")


def build_prompts(tokenizer, vllm_package_dir, prompt_set="golden"):
    """[(name, prompt ids)] for the prompts of `prompt_set`, in order: the eight, then for
    "extended" the extra short prompts and the medium ones."""
    if prompt_set not in SETS:
        raise ValueError(f"unknown prompt set {prompt_set}; known: {', '.join(SETS)}")
    short = SHORT + (EXTRA_SHORT if prompt_set == "extended" else [])
    sources = LONG + (MEDIUM if prompt_set == "extended" else [])
    prompts = []
    for name, chat, raw in short:
        ids = tokenizer.chat_ids(chat) if chat else tokenizer.encode(raw)
        prompts.append((name, ids))
    package = Path(vllm_package_dir)
    for name, relative, target in sources:
        prompts.append((name, long_prompt_ids(tokenizer, (package / relative).read_text(), target)))
    return prompts
