"""Find Node.js for the tests that run the browser JavaScript (one lookup for every test file).

Lookup order: `node` on PATH, then the NODE environment variable (the path to a node binary), then the
standard Windows install folders. Without Node those tests are reported as skipped, with the reason;
set REQUIRE_NODE=1 (CI, a release check) to make a missing Node fail them instead.
"""

from __future__ import annotations

import os
import shutil
import unittest
from typing import Callable, Optional, TypeVar

_WINDOWS_INSTALLS = (r"C:\Program Files\nodejs\node.exe", r"%LOCALAPPDATA%\Programs\nodejs\node.exe")

T = TypeVar("T", bound=type)


def find_node() -> Optional[str]:
    """Return the path of the Node.js binary, or None."""
    found = shutil.which("node")
    if found:
        return found
    configured = os.environ.get("NODE", "").strip()
    if configured:
        found = shutil.which(configured)  # a full path, or a command name on PATH
        if found:
            return found
    if os.name == "nt":
        for candidate in _WINDOWS_INSTALLS:
            path = os.path.expandvars(candidate)
            if os.path.isfile(path):
                return path
    return None


NODE = find_node()
REQUIRE_NODE = os.environ.get("REQUIRE_NODE", "").strip().lower() in ("1", "true", "yes")


def missing_node_message(what: str) -> str:
    missing = "Node.js not found (on PATH, via NODE=<path to node> or in the standard install folders)"
    if REQUIRE_NODE:
        return f"REQUIRE_NODE=1 but {missing}; {what} cannot run"
    return f"{missing}; {what} not run (REQUIRE_NODE=1 makes this a failure)"


def require_node(testcase: unittest.TestCase, what: str) -> str:
    """Return the Node binary for a test. Without one, skip the test, or fail it under REQUIRE_NODE=1."""
    if NODE:
        return NODE
    if REQUIRE_NODE:
        testcase.fail(missing_node_message(what))
    testcase.skipTest(missing_node_message(what))


def needs_node(what: str) -> Callable[[T], T]:
    """Class decorator for a TestCase that runs Node. With Node found, the class is unchanged. Without
    it, its setUpClass (which would start Node) doesn't run, and each test is skipped with the reason,
    or fails under REQUIRE_NODE=1."""

    def decorate(cls: T) -> T:
        if NODE is None:
            cls.setUpClass = classmethod(lambda _cls: None)  # type: ignore[attr-defined]
            cls.setUp = lambda self: require_node(self, what)  # type: ignore[attr-defined]
        return cls

    return decorate
