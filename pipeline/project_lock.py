"""Process-safe project leases shared by standalone MCP and studio operations.

The studio's claim collections retain a lease for the entire background job or
manual session. Standalone operations take a short exclusive guard. Lock files
live beside projects so deleting/resetting a project never replaces its lock.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import re
import threading


class ProjectBusy(ValueError):
    """Another process or studio operation currently owns this project."""


@dataclass
class _Held:
    descriptor: int
    count: int
    claims: bool
    thread: int


_HELD = {}
_MUTEX = threading.RLock()
_MISSING = object()
_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}\Z")


def _key(projects_dir, project):
    if not isinstance(project, str) or not _SLUG.fullmatch(project):
        raise ValueError("A project lease requires a canonical project slug")
    return os.path.abspath(projects_dir), project


def _open_lease(key):
    root = Path(key[0])
    directory = root / ".storyteller-locks"
    if directory.is_symlink():
        raise ValueError("The project lock directory must not be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory / f"{key[1]}.lock",
                         os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(descriptor)
        raise ProjectBusy("Another operation is active for this project. Retry when it finishes.") from exc
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


def _acquire(projects_dir, project, *, claims=False, state=False):
    key = _key(projects_dir, project)
    with _MUTEX:
        held = _HELD.get(key)
        if held is not None:
            # Studio manual sessions can legitimately overlay an active scene
            # job, while nested direct calls can reuse their own thread's guard.
            if not ((claims and held.claims) or (state and held.claims)
                    or (not claims and not held.claims and held.thread == threading.get_ident())):
                raise ProjectBusy("Another operation is active for this project. Retry when it finishes.")
            held.count += 1
        else:
            _HELD[key] = _Held(_open_lease(key), 1, claims, threading.get_ident())
    return key


def _release(key):
    with _MUTEX:
        held = _HELD[key]
        held.count -= 1
        if held.count == 0:
            del _HELD[key]
            fcntl.flock(held.descriptor, fcntl.LOCK_UN)
            os.close(held.descriptor)


@contextmanager
def project_guard(projects_dir, project):
    """Hold an exclusive lease for one complete direct-storage operation."""
    key = _acquire(projects_dir, project)
    try:
        yield
    finally:
        _release(key)


@contextmanager
def state_guard(project_dir):
    """Coordinate every state write, including older unclaimed studio routes.

    StateManager's process-local project RLock serializes same-process writers.
    A background studio worker may therefore borrow its process's retained job
    lease; a direct MCP guard is reusable only by its owning thread.
    """
    path = Path(os.path.abspath(project_dir))
    project = path.name
    if not _SLUG.fullmatch(project):
        # StateManager is also used on arbitrary user/test directories. Keep
        # those supported without relaxing the canonical project API's slugs.
        project = "state_" + hashlib.sha256(project.encode()).hexdigest()[:32]
    key = _acquire(path.parent, project, state=True)
    try:
        yield
    finally:
        _release(key)


def project_busy(projects_dir, project):
    """Check whether a local claim or a different process owns this project."""
    key = _key(projects_dir, project)
    with _MUTEX:
        if key in _HELD:
            return True
        try:
            descriptor = _open_lease(key)
        except ProjectBusy:
            return True
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
        return False


class ProjectClaimDict(dict):
    """Existing studio dictionary behavior with leases on live project keys."""
    def __init__(self, projects_dir):
        super().__init__()
        self.projects_dir = projects_dir
        self._leases = {}

    def __setitem__(self, key, value):
        if key not in self:
            self._leases[key] = _acquire(self.projects_dir(), key, claims=True)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        super().__delitem__(key)
        _release(self._leases.pop(key))

    def pop(self, key, default=_MISSING):
        if key not in self:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value = super().pop(key)
        _release(self._leases.pop(key))
        return value

    def popitem(self):
        key, value = super().popitem()
        _release(self._leases.pop(key))
        return key, value

    def clear(self):
        for key in list(self):
            self.pop(key)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self


class ProjectClaimSet(set):
    """Studio set claims, including (project, source) prompt-job keys."""
    def __init__(self, projects_dir, *, project_key=lambda value: value):
        super().__init__()
        self.projects_dir = projects_dir
        self.project_key = project_key
        self._leases = {}

    def add(self, value):
        if value not in self:
            self._leases[value] = _acquire(self.projects_dir(), self.project_key(value), claims=True)
            super().add(value)

    def discard(self, value):
        if value in self:
            super().discard(value)
            _release(self._leases.pop(value))

    def remove(self, value):
        if value not in self:
            raise KeyError(value)
        self.discard(value)

    def pop(self):
        value = super().pop()
        _release(self._leases.pop(value))
        return value

    def clear(self):
        for value in list(self):
            self.discard(value)

    def update(self, *iterables):
        for iterable in iterables:
            for value in iterable:
                self.add(value)

    def difference_update(self, *iterables):
        for iterable in iterables:
            for value in list(iterable):
                self.discard(value)

    def intersection_update(self, *iterables):
        keep = set(self).intersection(*iterables)
        self.difference_update(set(self) - keep)

    def symmetric_difference_update(self, iterable):
        values = set(iterable)
        old = set(self)
        self.difference_update(old & values)
        self.update(values - old)

    def __ior__(self, other):
        self.update(other)
        return self

    def __isub__(self, other):
        self.difference_update(other)
        return self

    def __iand__(self, other):
        self.intersection_update(other)
        return self

    def __ixor__(self, other):
        self.symmetric_difference_update(other)
        return self
