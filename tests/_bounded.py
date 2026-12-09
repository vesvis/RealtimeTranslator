"""Keep the test run bounded, so a regression that blocks fails a test instead of hanging the run.

- BoundedAsyncTestCase: an IsolatedAsyncioTestCase whose asyncSetUp, test method and asyncTearDown
  each must finish within ASYNC_TEST_TIMEOUT_S. A test stuck on an await (a full queue, a socket that
  never answers) fails with the await that hung in its traceback.
- wait_until: poll a condition with a deadline.
- The run watchdog: importing this module arms faulthandler.dump_traceback_later once per process.
  Every async test file imports it, and `python -m unittest discover -s tests` imports every test file
  before running any test, so the watchdog covers the whole run. If the process is still running after
  TEST_WATCHDOG_S seconds (default 300; the suite takes about 10 s), it prints every thread's traceback
  and exits with status 1. TEST_WATCHDOG_S=0 turns it off (e.g. for a debugger session).
"""

from __future__ import annotations

import asyncio
import faulthandler
import functools
import inspect
import os
import sys
import time
import types
import unittest
from typing import Any, Callable, Coroutine

ASYNC_TEST_TIMEOUT_S = 20.0  # the slowest async test takes about 0.5 s
WATCHDOG_S = float(os.environ.get("TEST_WATCHDOG_S", "300"))

if WATCHDOG_S > 0 and sys.__stderr__ is not None:
    faulthandler.dump_traceback_later(WATCHDOG_S, exit=True, file=sys.__stderr__)


class BoundedAsyncTestCase(unittest.IsolatedAsyncioTestCase):
    """IsolatedAsyncioTestCase with a deadline on asyncSetUp, the test method and asyncTearDown."""

    timeout_s = ASYNC_TEST_TIMEOUT_S

    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        for name in ("asyncSetUp", methodName, "asyncTearDown"):
            method = getattr(self, name, None)
            if inspect.iscoroutinefunction(method):
                setattr(self, name, self._with_deadline(name, method))

    def _with_deadline(self, name: str, method: Callable[[], Coroutine[Any, Any, Any]]) -> Callable[[], Any]:
        @functools.wraps(method)
        async def bounded(test: BoundedAsyncTestCase) -> Any:
            deadline = asyncio.timeout(test.timeout_s)
            try:
                async with deadline:
                    return await method()
            except TimeoutError:
                if not deadline.expired():
                    raise  # the test's own timeout, not this deadline
                raise AssertionError(f"{name} did not finish within {test.timeout_s:g}s; "
                                     "the traceback above shows the await that hung")

        # A bound method, like the one it replaces: unittest's loader treats a plain function found on
        # an instance as a static method, which breaks `python -m unittest module.Class.test_name`.
        return types.MethodType(bounded, self)


async def wait_until(predicate: Callable[[], Any], timeout: float = 3.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.005)
