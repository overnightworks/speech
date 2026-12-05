"""Health answers the hearing proof's tests share."""

from __future__ import annotations

from tests.support.speaking_health_support import health_of

HEALTH_READY = health_of()
HEALTH_NO_HEARING = health_of(hearing=False)
HEALTH_LOADING = health_of(speaking=False, hearing=False)
