"""CLI surface for explicit agy upload consent."""

from click.testing import CliRunner

from orchestrator.api import cli


def test_setup_help_exposes_explicit_agy_upload_consent_flag() -> None:
    result = CliRunner().invoke(cli.app, ["setup", "--help"])
    assert result.exit_code == 0, result.output
    assert "--accept-agy-upload-consent" in result.output
    assert "Google" in result.output or "upload" in result.output.lower()