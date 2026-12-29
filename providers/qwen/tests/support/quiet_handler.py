"""The request handler base of the fake servers, which logs no access."""

import http.server
from typing import override


# A handler names the standard base beside this one: ruff accepts a `do_GET` name
# only where that base is in the class statement.
class QuietRequestHandler(http.server.BaseHTTPRequestHandler):
    """Keeps the test output free of access logs."""

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Drop the access log line."""
