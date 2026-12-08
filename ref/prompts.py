"""Fixed prompts shared by the golden dumps and the eval harness."""

GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
HUMANEVAL_PREFIX = "Complete the following Python function. Return the full function in one ```python code block.\n\n```python\n"


def gsm8k_messages(question: str) -> list[dict]:
    return [{"role": "user", "content": question + GSM8K_SUFFIX}]


def humaneval_messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": HUMANEVAL_PREFIX + prompt + "```"}]


GSM8K_0 = (
    "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
    "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
    "How much in dollars does she make every day at the farmers' market?"
)
HUMANEVAL_0 = '''from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
'''
CHAT_0 = "Write a short, friendly note (3-4 sentences) inviting my neighbor to a weekend barbecue."

GSM8K_TRAIN_0 = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                 "How many clips did Natalia sell altogether in April and May?")

GOLDEN_PROMPTS = {
    "natalia": gsm8k_messages(GSM8K_TRAIN_0),
    "gsm8k0": gsm8k_messages(GSM8K_0),
    "humaneval0": humaneval_messages(HUMANEVAL_0),
    "chat0": [{"role": "user", "content": CHAT_0}],
}

# Calibration set (disjoint from the golden/eval prompts): math (GSM8K train style), code, chat.
CALIB_PROMPTS = {
    "c_math1": gsm8k_messages("James writes a 3-page letter to 2 different friends twice a week. How many pages "
                              "does he write a year?"),
    "c_math2": gsm8k_messages("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
                              "babysitting. How much did she earn?"),
    "c_code1": [{"role": "user", "content": "Write a Python function `merge_intervals(intervals)` that merges "
                                            "overlapping intervals and returns them sorted. Include a docstring."}],
    "c_code2": [{"role": "user", "content": "Implement binary search in C++ over a sorted std::vector<int> and "
                                            "explain its complexity briefly."}],
    "c_chat1": [{"role": "user", "content": "What are three tips for sleeping better? Keep it concise."}],
    "c_chat2": [{"role": "user", "content": "Summarize the causes of the French Revolution in one paragraph."}],
}
