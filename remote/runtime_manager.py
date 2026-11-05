from __future__ import annotations

from pathlib import Path

from remote.colab_cli import ColabCLI


class RuntimeManager:
    """Manage the lifecycle of a Google Colab runtime."""

    def __init__(
        self,
        session_name: str = "ctesteval",
        gpu: str | None = "T4",
        cli: ColabCLI | None = None,
    ):
        self.session_name = session_name
        self.gpu = gpu
        self.cli = cli or ColabCLI()
        self._started = False

    def start(self) -> str:
        """Create a new Colab runtime."""

        if self._started:
            raise RuntimeError(
                "This RuntimeManager already started a session."
            )

        output = self.cli.new_session(
            session=self.session_name,
            gpu=self.gpu,
        )

        self._started = True

        return output

    def status(self) -> str:
        """Get the runtime status."""

        return self.cli.status(self.session_name)

    def install_packages(self, packages: list[str]) -> str:
        """Install Python packages on the remote runtime."""

        self._require_started()

        return self.cli.install(
            self.session_name,
            packages,
        )

    def install_requirements(
        self,
        requirements_file: str | Path,
    ) -> str:
        """Install packages from a local requirements file."""

        self._require_started()

        return self.cli.install_requirements(
            self.session_name,
            requirements_file,
        )

    def execute(
        self,
        script: str | Path,
        timeout: int | None = None,
    ) -> str:
        """Execute a local Python script remotely."""

        self._require_started()

        return self.cli.execute(
            session=self.session_name,
            script=script,
            timeout=timeout,
        )

    def upload(
        self,
        local_path: str | Path,
        remote_path: str,
    ) -> str:
        """Upload a local file to Colab."""

        self._require_started()

        return self.cli.upload(
            self.session_name,
            local_path,
            remote_path,
        )

    def download(
        self,
        remote_path: str,
        local_path: str | Path,
    ) -> str:
        """Download a remote file."""

        self._require_started()

        return self.cli.download(
            self.session_name,
            remote_path,
            local_path,
        )

    def stop(self) -> str:
        """Stop and release the Colab runtime."""

        if not self._started:
            return "No active session managed by this instance."

        try:
            return self.cli.stop(self.session_name)
        finally:
            self._started = False

    def _require_started(self):
        if not self._started:
            raise RuntimeError(
                "No active runtime. Call start() first."
            )

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False
