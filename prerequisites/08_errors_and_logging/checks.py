import json
import logging


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def check_parse_ok(m):
    """parse_int_setting parses valid values"""
    assert m.parse_int_setting("RAG_TOP_K", " 42 ") == 42
    assert m.parse_int_setting("RAG_TOP_K", "0") == 0


def check_parse_chained(m):
    """parse_int_setting raises a chained ConfigError for non-integers"""
    try:
        m.parse_int_setting("RAG_EMBEDDING_DIM", "384d")
    except m.ConfigError as exc:
        assert "RAG_EMBEDDING_DIM" in str(exc) and "384d" in str(exc), str(exc)
        assert isinstance(exc.__cause__, ValueError), "use `raise ConfigError(...) from exc`"
    else:
        raise AssertionError("should raise ConfigError")


def check_parse_minimum(m):
    """parse_int_setting enforces the minimum"""
    try:
        m.parse_int_setting("RAG_TOP_K", "0", minimum=1)
    except m.ConfigError as exc:
        assert "RAG_TOP_K" in str(exc)
    else:
        raise AssertionError("below minimum should raise ConfigError")


def check_process_all(m):
    """process_all isolates failures, records and logs them"""
    capture = _Capture()
    m.log.addHandler(capture)
    m.log.propagate = False  # keep the expected traceback out of the console
    try:

        def load(name):
            if name.endswith(".bin"):
                raise ValueError("unsupported")
            return name.upper()

        results, errors = m.process_all(["a.md", "b.bin", "c.md"], load)
    finally:
        m.log.removeHandler(capture)
        m.log.propagate = True
    assert results == ["A.MD", "C.MD"], results
    assert errors == ["b.bin: unsupported"], errors
    assert capture.records and capture.records[0].exc_info, "use log.exception(...)"


def check_process_all_keyboard_interrupt(m):
    """process_all does not swallow KeyboardInterrupt"""
    m.process_all([], str)

    def interrupt(_):
        raise KeyboardInterrupt

    try:
        m.process_all([1], interrupt)
    except KeyboardInterrupt:
        return
    raise AssertionError("KeyboardInterrupt must propagate: catch Exception, not BaseException")


def _format(m, msg, *args, extra=None, exc_info=None):
    logger = logging.getLogger("prereq.check")
    record = logger.makeRecord(
        "prereq.check", logging.INFO, __file__, 1, msg, args, exc_info, extra=extra
    )
    return m.JsonFormatter().format(record)


def check_json_formatter_basic(m):
    """JsonFormatter emits one JSON line with level, logger, event"""
    line = _format(m, "loaded %d chunks", 12)
    assert "\n" not in line, "one line per record"
    data = json.loads(line)
    assert data["level"] == "INFO" and data["logger"] == "prereq.check"
    assert data["event"] == "loaded 12 chunks"
    assert "args" not in data and "msg" not in data, "skip the standard LogRecord attributes"


def check_json_formatter_extra(m):
    """JsonFormatter includes extra fields and survives odd values"""
    from pathlib import Path

    data = json.loads(
        _format(m, "answer", extra={"request_id": "r1", "timings": {"total": 1.5}, "p": Path("a")})
    )
    assert data["request_id"] == "r1" and data["timings"] == {"total": 1.5}
    assert data["p"] == "a", "non-serialisable values -> str()"
    assert "exc" not in data


def check_json_formatter_exception(m):
    """JsonFormatter adds the traceback under 'exc'"""
    import sys

    try:
        1 / 0
    except ZeroDivisionError:
        info = sys.exc_info()
    data = json.loads(_format(m, "failed", exc_info=info))
    assert "ZeroDivisionError" in data["exc"]


CHECKS = [
    check_parse_ok,
    check_parse_chained,
    check_parse_minimum,
    check_process_all,
    check_process_all_keyboard_interrupt,
    check_json_formatter_basic,
    check_json_formatter_extra,
    check_json_formatter_exception,
]
