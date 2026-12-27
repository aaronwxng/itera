"""Container entry point. Never import or run this on the host."""

import contextlib
import hashlib
import json
import os
import sys


def encode(value):
    # Keep oversized strings and million-digit integers off the wire.
    if type(value) is int and value.bit_length() > 4096:
        return {"integer_digest": hashlib.sha256(hex(value).encode()).hexdigest()}
    if type(value) is str and len(value) > 4096:
        return {"string_digest": hashlib.sha256(value.encode()).hexdigest()}
    if type(value) is tuple:
        return {"tuple": [encode(x) for x in value]}
    if type(value) is list:
        if len(value) > 16 and all(type(x) is str for x in value):
            return {
                "strings_digest": hashlib.sha256(json.dumps(value).encode()).hexdigest()
            }
        return [encode(x) for x in value]
    if type(value) is dict:
        return {"mapping": value}
    return value


def main():
    source, name, inputs = json.load(sys.stdin)
    scope = {"__name__": "submission"}
    try:
        with (
            open(os.devnull, "w") as sink,
            contextlib.redirect_stdout(sink),
            contextlib.redirect_stderr(sink),
        ):
            exec(source, scope)  # noqa: S102 - only inside the disposable container
            if not callable(scope.get(name)):
                return '"invalid_source"'
            return json.dumps(
                [encode(scope[name](*args)) for args in inputs], allow_nan=False
            )
    except SyntaxError:
        return '"invalid_source"'
    except Exception:  # noqa: BLE001 - candidate errors never cross the boundary
        return '"runtime_error"'


if __name__ == "__main__":
    if not os.path.exists("/.dockerenv") or os.getuid() != 65534:
        raise SystemExit("Requires the sandbox")
    print(main())
