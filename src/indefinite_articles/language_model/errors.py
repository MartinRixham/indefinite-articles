"""What goes wrong when asking the LLM."""


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    """The server can't be reached, stopped making progress, or ran out of time.

    Callers working through a list should stop and try again later rather than
    move on to the next item."""
