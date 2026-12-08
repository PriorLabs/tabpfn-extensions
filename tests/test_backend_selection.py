"""Tests for TabPFN backend selection in tabpfn_extensions.utils.

These tests exercise get_tabpfn_models, the function that decides whether the
local (tabpfn) or the API/client (tabpfn-client) backend is used. Its decision
depends on exactly three module-level globals:

- USE_TABPFN_LOCAL, the boolean derived from the environment variable of the
  same name,
- LocalTabPFNClassifier, the local backend class, or None if tabpfn is not
  importable,
- ClientTabPFNClassifier, the client backend class, or None if tabpfn-client is
  not importable.

Because those are module globals that the function looks up at call time, the
tests simulate every install and configuration combination by monkeypatching
them on the utils module. No real models, no network, and no need for eight
different environments.

The saved setting (set_backend) is tested against a temporary config directory.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tabpfn_extensions import utils


# Throwaway stand-ins for the four backend classes. The tests only ever check
# which class object came back (its identity), never behaviour, so empty classes
# suffice.
class _FakeLocalClassifier:
    pass


class _FakeLocalRegressor:
    pass


class _FakeClientClassifier:
    pass


class _FakeClientRegressor:
    pass


def _set_backends(
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_local: bool,
    local_present: bool,
    client_present: bool,
) -> None:
    """Patch the three globals get_tabpfn_models reads, simulating one scenario.

    A backend that is not installed is represented by its globals being None,
    exactly what the except ImportError fallbacks in utils bind them to.
    """
    monkeypatch.setattr(utils, "USE_TABPFN_LOCAL", use_local)
    monkeypatch.setattr(
        utils, "LocalTabPFNClassifier", _FakeLocalClassifier if local_present else None
    )
    monkeypatch.setattr(
        utils, "LocalTabPFNRegressor", _FakeLocalRegressor if local_present else None
    )
    monkeypatch.setattr(
        utils,
        "ClientTabPFNClassifier",
        _FakeClientClassifier if client_present else None,
    )
    monkeypatch.setattr(
        utils, "ClientTabPFNRegressor", _FakeClientRegressor if client_present else None
    )


# The full decision table. expected is one of "local", "client" or "error".
# Backend selection is symmetric: the flag picks the backend, and if the selected
# backend is missing the function raises ImportError naming it. It never silently
# falls back to the other backend.
_DECISION_TABLE = [
    # use_local, local_present, client_present, expected
    pytest.param(True, True, True, "local", id="row1-local-flag-both-present"),
    pytest.param(True, True, False, "local", id="row2-local-flag-local-only"),
    pytest.param(True, False, True, "error", id="row3-local-flag-local-missing"),
    pytest.param(True, False, False, "error", id="row4-local-flag-none-present"),
    pytest.param(False, True, True, "client", id="row5-client-flag-both-present"),
    pytest.param(False, True, False, "error", id="row6-client-flag-client-missing"),
    pytest.param(False, False, True, "client", id="row7-client-flag-client-only"),
    pytest.param(False, False, False, "error", id="row8-client-flag-none-present"),
]


@pytest.mark.parametrize(
    ("use_local", "local_present", "client_present", "expected"), _DECISION_TABLE
)
def test_get_tabpfn_models_selection(
    monkeypatch: pytest.MonkeyPatch,
    use_local: bool,
    local_present: bool,
    client_present: bool,
    expected: str,
) -> None:
    """get_tabpfn_models returns the selected backend, or raises if it is missing."""
    _set_backends(
        monkeypatch,
        use_local=use_local,
        local_present=local_present,
        client_present=client_present,
    )

    if expected == "error":
        with pytest.raises(ImportError):
            utils.get_tabpfn_models()
        return

    classifier, regressor = utils.get_tabpfn_models()
    if expected == "local":
        assert classifier is _FakeLocalClassifier
        assert regressor is _FakeLocalRegressor
    else:  # "client"
        assert classifier is _FakeClientClassifier
        assert regressor is _FakeClientRegressor


def test_local_backend_missing_error_names_local_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When local is requested but absent, the error names the local backend.

    The client is present here, so this also pins that the function does not
    quietly use it. It must fail, and the message must point at tabpfn and the
    flag, not at the client.
    """
    _set_backends(monkeypatch, use_local=True, local_present=False, client_present=True)

    with pytest.raises(ImportError) as excinfo:
        utils.get_tabpfn_models()

    message = str(excinfo.value)
    assert "Local TabPFN backend requested" in message
    assert "pip install tabpfn" in message
    # Must not be the client error message (guards against swapped branches).
    assert "API/client TabPFN backend requested" not in message


def test_client_backend_missing_error_names_client_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the client is requested but absent, the error names the client backend."""
    _set_backends(
        monkeypatch, use_local=False, local_present=True, client_present=False
    )

    with pytest.raises(ImportError) as excinfo:
        utils.get_tabpfn_models()

    message = str(excinfo.value)
    assert "API/client TabPFN backend requested" in message
    assert "pip install tabpfn-client" in message
    # Must not be the local error message (guards against swapped branches).
    assert "Local TabPFN backend requested" not in message


@pytest.fixture
def config_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(utils, "user_config_dir", lambda *_: str(tmp_path / "cfg"))
    monkeypatch.delenv("USE_TABPFN_LOCAL", raising=False)
    _set_backends(monkeypatch, use_local=True, local_present=True, client_present=True)
    return tmp_path / "cfg"


@pytest.mark.parametrize(
    ("env", "saved", "use_local"),
    [
        (None, None, True),
        (None, "client", False),
        (None, "local", True),
        ("true", "client", True),
        ("false", "local", False),
    ],
)
def test_resolution_order(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    env: str | None,
    saved: str | None,
    use_local: bool,
) -> None:
    if saved is not None:
        utils.set_backend(saved)
    if env is not None:
        monkeypatch.setenv("USE_TABPFN_LOCAL", env)

    assert utils._resolve_use_local() is use_local


@pytest.mark.parametrize(
    "content", ["", "not json", "[]", "{}", '{"backend": "cloud"}']
)
def test_invalid_config_file_warns_and_keeps_default(
    config_dir: Path, content: str
) -> None:
    config_dir.mkdir()
    (config_dir / "extensions.json").write_text(content)

    with pytest.warns(UserWarning, match="Ignoring invalid TabPFN backend"):
        assert utils._resolve_use_local() is True


def test_set_backend_rejects_unknown_name(config_dir: Path) -> None:
    with pytest.raises(ValueError, match="'client' or 'local'"):
        utils.set_backend("api-client")

    assert not config_dir.exists()


@pytest.mark.parametrize("choice", ["client", "local"])
def test_set_backend_rejects_missing_package(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path, choice: str
) -> None:
    _set_backends(
        monkeypatch, use_local=True, local_present=False, client_present=False
    )

    with pytest.raises(ImportError, match="pip install tabpfn"):
        utils.set_backend(choice)

    assert not config_dir.exists()


def test_saved_backend_is_used_by_the_next_process(tmp_path: Path) -> None:
    """Save in one interpreter, import in fresh ones, with a stub tabpfn-client."""
    (tmp_path / "tabpfn_client.py").write_text(
        "class TabPFNClassifier: pass\nclass TabPFNRegressor: pass\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "USE_TABPFN_LOCAL"}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), *sys.path])
    env["TABPFN_DISABLE_TELEMETRY"] = "1"

    def run(code: str, **extra_env: str) -> str:
        # Redirected before the import, which is when the setting is read.
        setup = (
            "import sys, platformdirs\n"
            "platformdirs.user_config_dir = lambda *_: sys.argv[1]\n"
            "import tabpfn_extensions\n"
        )
        return subprocess.run(  # noqa: S603 (fixed argv, test only)
            [sys.executable, "-c", setup + code, str(tmp_path / "cfg")],
            env={**env, **extra_env},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    show = "print(tabpfn_extensions.TabPFNClassifier.__name__)"
    assert run(show) == "TabPFNClassifier"
    run("tabpfn_extensions.set_backend('client')")
    assert run(show) == "ClientTabPFNClassifier"
    assert run(show, USE_TABPFN_LOCAL="true") == "TabPFNClassifier"
