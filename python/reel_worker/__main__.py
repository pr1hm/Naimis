from __future__ import annotations

import json
import sys

from reel_worker.protocol import WorkerSession
from reel_worker.schemas import WorkerResponse


def main() -> int:
    session = WorkerSession()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = WorkerResponse(
                request_id="",
                ok=False,
                error_code="invalid_json",
                error_message=str(exc),
            )
            sys.stdout.write(resp.model_dump_json() + "\n")
            sys.stdout.flush()
            continue

        resp = session.handle_request(req)
        sys.stdout.write(resp.model_dump_json() + "\n")
        sys.stdout.flush()
        if req.get("op") == "shutdown":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
