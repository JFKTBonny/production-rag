import inspect
import itertools
import json
import tempfile
import time
from pathlib import Path


def check_batched_basic(m):
    """batched splits into fixed-size lists"""
    assert list(m.batched([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert list(m.batched([], 3)) == []
    assert list(m.batched("abc", 5)) == [["a", "b", "c"]]


def check_batched_lazy(m):
    """batched is a lazy generator and works on infinite input"""

    def endless():
        # An "infinite" stream that fails loudly instead of hanging forever
        # if an implementation tries to read all of it.
        for i in itertools.count():
            if i > 1000:
                raise AssertionError("batched read far too many items: don't call list(items)")
            yield i

    gen = m.batched(endless(), 3)
    assert inspect.isgenerator(gen), "use yield"
    assert next(gen) == [0, 1, 2] and next(gen) == [3, 4, 5]


def check_batched_validation(m):
    """batched rejects size < 1"""
    list(m.batched([1], 1))
    try:
        list(m.batched([1, 2], 0))
    except ValueError:
        return
    raise AssertionError("batched(..., 0) should raise ValueError")


def check_read_jsonl(m):
    """read_jsonl parses lines lazily and skips blank lines"""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "golden.jsonl"
        path.write_text(json.dumps({"id": 1}) + "\n\n  \n" + json.dumps({"id": 2}) + "\n")
        gen = m.read_jsonl(path)
        assert inspect.isgenerator(gen), "use yield"
        assert list(gen) == [{"id": 1}, {"id": 2}]


def check_read_jsonl_errors(m):
    """read_jsonl reports the line number of invalid JSON"""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "golden.jsonl"
        path.write_text('{"ok": 1}\n\n{broken\n')
        try:
            list(m.read_jsonl(path))
        except ValueError as exc:
            assert ":3:" in str(exc), f"message should contain ':3:', got {exc}"
        else:
            raise AssertionError("invalid JSON should raise ValueError")


def check_stage_timer(m):
    """stage_timer records elapsed milliseconds"""
    timings = {}
    with m.stage_timer(timings, "embed"):
        time.sleep(0.02)
    assert "embed" in timings
    assert 15 <= timings["embed"] < 1000, f"expected ~20 ms, got {timings['embed']}"


def check_stage_timer_on_error(m):
    """stage_timer records even when the block raises, and re-raises"""

    class StageFailed(Exception):
        # A dedicated exception type. Catching RuntimeError here would also
        # catch NotImplementedError (one of its subclasses) and hide the real state.
        pass

    timings = {}
    try:
        with m.stage_timer(timings, "generate"):
            raise StageFailed("timeout")
    except StageFailed:
        pass
    else:
        raise AssertionError("the exception must propagate")
    assert "generate" in timings, "use try/finally around the yield"


def check_transaction_commit(m):
    """Transaction commits on success"""
    log = []
    with m.Transaction(log) as tx:
        tx.execute("INSERT 1")
        tx.execute("INSERT 2")
    assert log == ["BEGIN", "INSERT 1", "INSERT 2", "COMMIT"], log


def check_transaction_rollback(m):
    """Transaction rolls back on error and doesn't swallow it"""
    log = []
    try:
        with m.Transaction(log) as tx:
            tx.execute("DELETE")
            raise KeyError("boom")
    except KeyError:
        pass
    else:
        raise AssertionError("exception must propagate (return False from __exit__)")
    assert log == ["BEGIN", "DELETE", "ROLLBACK"], log


CHECKS = [
    check_batched_basic,
    check_batched_lazy,
    check_batched_validation,
    check_read_jsonl,
    check_read_jsonl_errors,
    check_stage_timer,
    check_stage_timer_on_error,
    check_transaction_commit,
    check_transaction_rollback,
]
