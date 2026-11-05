from __future__ import annotations

import shutil
import subprocess

from pathlib import Path
from typing import Sequence


class ColabCLIError(RuntimeError):
    """Raised when a Google Colab CLI command fails."""


class ColabCLI:
    """Python wrapper around the Google Colab CLI."""

    def __init__(
        self,
        executable: str = "colab",
        default_timeout: int = 3600,
    ):
        self.executable = executable
        self.default_timeout = default_timeout

        if shutil.which(self.executable) is None:
            raise FileNotFoundError(
                f"'{self.executable}' was not found. "
                "Install Google Colab CLI first."
            )

    def run(
        self,
        args: Sequence[str],
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Execute a Colab CLI command."""

        command = [self.executable, *map(str, args)]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout or self.default_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ColabCLIError(
                f"Colab command timed out: {' '.join(command)}"
            ) from exc

        if result.returncode != 0:
            raise ColabCLIError(
                f"Colab command failed: {' '.join(command)}\n"
                f"Exit code: {result.returncode}\n"
                f"STDOUT:\n{result.stdout}\n"
                f"STDERR:\n{result.stderr}"
            )

        return result

    def version(self) -> str:
        result = self.run(["version"])
        return result.stdout.strip()

    def sessions(self) -> str:
        result = self.run(["sessions"])
        return result.stdout

    def new_session(
        self,
        session: str,
        gpu: str | None = "T4",
    ) -> str:
        args = ["new", "-s", session]

        if gpu:
            args.extend(["--gpu", gpu])

        result = self.run(args)
        return result.stdout

    def status(self, session: str) -> str:
        result = self.run(["status", "-s", session])
        return result.stdout

    def stop(self, session: str) -> str:
        result = self.run(["stop", "-s", session])
        return result.stdout

    def install(
        self,
        session: str,
        packages: Sequence[str],
    ) -> str:
        if not packages:
            return ""

        args = ["install", "-s", session, *packages]
        result = self.run(args)
        return result.stdout

    def install_requirements(
        self,
        session: str,
        requirements_file: str | Path,
    ) -> str:
        requirements_file = Path(requirements_file).resolve()

        if not requirements_file.is_file():
            raise FileNotFoundError(requirements_file)

        result = self.run([
            "install",
            "-s",
            session,
            "-r",
            str(requirements_file),
        ])

        return result.stdout

    def execute(
        self,
        session: str,
        script: str | Path,
        timeout: int | None = None,
    ) -> str:
        script = Path(script).resolve()

        if not script.is_file():
            raise FileNotFoundError(script)

        result = self.run(
            ["exec", "-s", session, "-f", str(script)],
            timeout=timeout,
        )

        return result.stdout

    def upload(
        self,
        session: str,
        local_path: str | Path,
        remote_path: str,
    ) -> str:
        local_path = Path(local_path).resolve()

        if not local_path.exists():
            raise FileNotFoundError(local_path)

        result = self.run([
            "upload",
            "-s",
            session,
            str(local_path),
            remote_path,
        ])

        return result.stdout

    def download(
        self,
        session: str,
        remote_path: str,
        local_path: str | Path,
    ) -> str:
        local_path = Path(local_path).resolve()
        local_path.parent.mkdir(parents=True, exist_ok=True)

        result = self.run([
            "download",
            "-s",
            session,
            remote_path,
            str(local_path),
        ])

        return result.stdout
