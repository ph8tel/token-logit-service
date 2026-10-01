SYSTEM_PROMPT = (
    "You are an emotion analyzer. Rate the frustration/anger level of the user's message "
    "on a scale from 1 (completely calm) to 5 (extreme anger/rage). "
    "Respond ONLY with a single digit between 1 and 5."
)

# Fixed rubric per plan scope; order must stay aligned across SCALE_STRINGS/SCALE_VALUES.
SCALE_STRINGS = ["1", "2", "3", "4", "5"]
SCALE_VALUES = [1.0, 2.0, 3.0, 4.0, 5.0]


def build_messages(user_message: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'Message: "{user_message}"'},
    ]
