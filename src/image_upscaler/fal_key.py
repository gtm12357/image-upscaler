"""The fal API key, read from 1Password at start-up and kept only in memory."""

from __future__ import annotations

import os
import shutil
import subprocess

# The 1Password secret reference the key is read from; override with IMAGE_UPSCALER_OP_REF.
DEFAULT_OP_REF = "op://Denovo — Dev Tools/FAL_KEY/credential"
ENV_OP_REF = "IMAGE_UPSCALER_OP_REF"
OP_TIMEOUT_S = 60


class FalKeyError(RuntimeError):
    """The key could not be read; the message says what to fix, never the key."""


def op_ref() -> str:
    """The secret reference in use: the environment's, else the default."""
    return os.environ.get(ENV_OP_REF, DEFAULT_OP_REF)


def read_fal_key() -> str:
    """The fal key from 1Password via `op read`, or FalKeyError explaining what is missing."""
    ref = op_ref()
    if shutil.which("op") is None:
        raise FalKeyError("The 1Password CLI (`op`) is not installed or not on PATH.")
    try:
        done = subprocess.run(
            ["op", "read", "--no-newline", ref],
            capture_output=True,
            text=True,
            timeout=OP_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise FalKeyError("1Password did not answer in time (is it waiting for you to unlock it?).") from None
    key = done.stdout.strip()
    if done.returncode != 0 or not key:
        hint = (
            " OP_SERVICE_ACCOUNT_TOKEN is set in this shell, so `op` is using a service account: it needs access "
            "to that vault, or unset it to use your own 1Password sign-in."
            if os.environ.get("OP_SERVICE_ACCOUNT_TOKEN")
            else " Sign in with `op signin` (or unlock the 1Password app) and check the vault and item names."
        )
        raise FalKeyError(f"Could not read {ref} from 1Password.{hint}")
    return key
