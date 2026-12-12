import inspect


def check_token_counter(m):
    """make_token_counter returns a configured closure"""
    four = m.make_token_counter(4)
    assert four("") == 0
    assert four("abcd") == 1 and four("abcde") == 2, "round UP (ceil)"
    three = m.make_token_counter(3)
    assert three("x" * 9) == 3 and four("x" * 9) == 3
    assert callable(four)


def check_token_counter_validation(m):
    """make_token_counter validates eagerly"""
    m.make_token_counter(1)
    for bad in (0, -2):
        try:
            m.make_token_counter(bad)
        except ValueError:
            continue
        raise AssertionError(f"make_token_counter({bad}) should raise ValueError at once")


def check_call_counter(m):
    """tick/reset share private state, and counters are independent"""
    tick, reset = m.make_call_counter()
    assert [tick(), tick(), tick()] == [1, 2, 3]
    reset()
    assert tick() == 1
    other_tick, _ = m.make_call_counter()
    assert other_tick() == 1, "each make_call_counter() needs its own state"


def check_retry_success_after_failures(m):
    """retry re-runs on listed exceptions and returns the result"""
    attempts = []

    @m.retry(times=3, exceptions=(ConnectionError,))
    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("blip")
        return "ok"

    assert flaky() == "ok" and len(attempts) == 3


def check_retry_gives_up(m):
    """retry re-raises after the last attempt and doesn't retry other errors"""
    attempts = []

    @m.retry(times=2, exceptions=(ConnectionError,))
    def always_fails():
        attempts.append(1)
        raise ConnectionError("down")

    try:
        always_fails()
    except ConnectionError:
        pass
    else:
        raise AssertionError("should re-raise ConnectionError")
    assert len(attempts) == 2

    other = []

    @m.retry(times=5, exceptions=(ConnectionError,))
    def bad_input():
        other.append(1)
        raise ValueError("not retryable")

    try:
        bad_input()
    except ValueError:
        pass
    assert len(other) == 1, "non-listed exceptions must not be retried"


def check_retry_metadata(m):
    """retry keeps __name__/__doc__ and validates times"""

    @m.retry(times=1)
    def documented():
        """Original docs."""
        return 1

    assert documented() == 1
    assert documented.__name__ == "documented" and documented.__doc__ == "Original docs."
    try:
        m.retry(times=0)
    except ValueError:
        pass
    else:
        raise AssertionError("retry(times=0) should raise ValueError")


def check_count_calls(m):
    """count_calls exposes a .calls counter"""

    @m.count_calls
    def add(a, b):
        return a + b

    assert add.calls == 0
    assert add(1, 2) == 3 and add(b=1, a=1) == 2
    assert add.calls == 2 and add.__name__ == "add"


def check_keyword_only(m):
    """search has a keyword-only top_k"""
    assert m.search("x", top_k=2) == ["x#0", "x#1"]
    assert len(m.search("y")) == 5
    param = inspect.signature(m.search).parameters["top_k"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY, "put a * before top_k"


CHECKS = [
    check_token_counter,
    check_token_counter_validation,
    check_call_counter,
    check_retry_success_after_failures,
    check_retry_gives_up,
    check_retry_metadata,
    check_count_calls,
    check_keyword_only,
]
