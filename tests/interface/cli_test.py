"""Contains tests for the cindra command-line interface."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import click
import pytest
from click.testing import Result, CliRunner
from ataraxis_base_utilities import error_format

from cindra.interface import cli
from cindra.dataclasses import MultiRecordingConfiguration, SingleRecordingConfiguration
from cindra.interface.cli import _AGENT_REPLACEMENTS, AgentGuardedGroup, cindra_cli, report_command_failure
from cindra.interface.gui_cli import cindra_gui

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def human_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Removes the AI agent environment variables, so that each test starts from a human caller."""
    for variable in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "ATARAXIS_AGENT_CLI"):
        monkeypatch.delenv(name=variable, raising=False)


class TestAgentGuard:
    """Tests the refusal of AI agent calls to the commands replaced by MCP tools."""

    def test_replacements_cover_every_command(self) -> None:
        """Verifies that every command of both CLIs carries a replacement entry and every entry names a command."""
        commands = {
            **_collect_commands(group=cindra_cli, path="cindra"),
            **_collect_commands(group=cindra_gui, path="cindra-gui"),
        }

        assert {path for path, command in commands.items() if not isinstance(command, click.Group)} == set(
            _AGENT_REPLACEMENTS
        )
        assert isinstance(cindra_cli, AgentGuardedGroup)
        assert isinstance(cindra_gui, AgentGuardedGroup)
        assert all(
            isinstance(command, AgentGuardedGroup) for command in commands.values() if isinstance(command, click.Group)
        )

    @pytest.mark.parametrize(
        "environment, group, arguments, expected",
        [
            ({}, cindra_cli, ["gpu"], "gpu"),
            ({"CLAUDECODE": "1"}, cindra_cli, ["gpu"], "gpu"),
            ({"CLAUDE_CODE_CHILD_SESSION": "1", "ATARAXIS_AGENT_CLI": "1"}, cindra_cli, ["gpu"], "gpu"),
            ({"CLAUDE_CODE_CHILD_SESSION": "1"}, cindra_cli, ["gpu", "--help"], "gpu"),
            ({"CLAUDE_CODE_CHILD_SESSION": "1"}, cindra_cli, ["omp"], "omp"),
            ({"CLAUDE_CODE_CHILD_SESSION": "1"}, cindra_cli, ["mcp"], "mcp"),
            ({"CLAUDE_CODE_CHILD_SESSION": "1"}, cindra_gui, ["mcp"], "mcp"),
        ],
    )
    def test_allowed_calls_pass(
        self,
        monkeypatch: pytest.MonkeyPatch,
        environment: dict[str, str],
        group: click.Group,
        arguments: list[str],
        expected: str,
    ) -> None:
        """Verifies that human, MCP server, override, help, and unreplaced command calls pass the guard."""
        for variable, value in environment.items():
            monkeypatch.setenv(name=variable, value=value)

        _, command, _ = group.resolve_command(ctx=click.Context(command=group, info_name=group.name), args=arguments)

        assert command is not None
        assert command.name == expected

    @pytest.mark.parametrize(
        "group, arguments, command, tool, server",
        [
            (cindra_cli, ["run"], "cindra run", "execute_full_pipeline_tool", "cindra-mcp"),
            (cindra_cli, ["configure"], "cindra configure", "generate_config_file_tool", "cindra-mcp"),
            (cindra_gui, ["roi"], "cindra-gui roi", "launch_viewer_tool", "cindra-gui"),
        ],
    )
    def test_agent_call_is_refused(
        self,
        monkeypatch: pytest.MonkeyPatch,
        group: click.Group,
        arguments: list[str],
        command: str,
        tool: str,
        server: str,
    ) -> None:
        """Verifies that an AI agent's call to a replaced command is refused before the command runs."""
        monkeypatch.setenv(name="CLAUDE_CODE_CHILD_SESSION", value="1")

        result = CliRunner().invoke(cli=group, args=arguments)

        assert isinstance(result.exception, PermissionError)
        assert f"'{command}'" in str(result.exception)
        assert tool in str(result.exception)
        assert f"the {server} MCP server" in str(result.exception)
        assert "cindra:cli-reference" in str(result.exception)


class TestConfigureCommand:
    """Tests the destination the configuration generation command resolves from its name option."""

    def test_dotted_name_keeps_every_component(self, tmp_path: Path) -> None:
        """Verifies that a name carrying a dot is extended rather than truncated at its last dot."""
        result = _configure(output_path=tmp_path, name="mouse5_2024.03.01")

        assert result.exit_code == 0
        assert (tmp_path / "mouse5_2024.03.01.yaml").exists()
        assert not (tmp_path / "mouse5_2024.03.yaml").exists()

    def test_yml_name_is_normalized_to_yaml(self, tmp_path: Path) -> None:
        """Verifies that a '.yml' name resolves to the '.yaml' extension the pipeline loader requires."""
        result = _configure(output_path=tmp_path, name="session.yml")

        assert result.exit_code == 0
        assert (tmp_path / "session.yaml").exists()

    def test_omitted_name_uses_the_default(self, tmp_path: Path) -> None:
        """Verifies that the single-recording default name is used when no name is supplied."""
        result = _configure(output_path=tmp_path)

        assert result.exit_code == 0
        assert (tmp_path / "cindra_sd_conf.yaml").exists()

    def test_blank_name_is_rejected(self, tmp_path: Path) -> None:
        """Verifies that a whitespace-only name errors instead of writing a file beside the output directory."""
        result = _configure(output_path=tmp_path, name="   ")

        assert result.exit_code == 2
        assert "must carry at least one non-whitespace" in result.output
        assert "Traceback" not in result.output
        assert list(tmp_path.iterdir()) == []
        assert not (tmp_path.parent / f"{tmp_path.name}.yaml").exists()


class TestRegisterDeviceOption:
    """Tests the CUDA device index the run command hands the plane-registration stage."""

    def test_negative_index_is_rejected(self, tmp_path: Path) -> None:
        """Verifies that a negative index errors instead of reaching the registration stage as a device selector."""
        configuration_path = tmp_path / "configuration.yaml"
        SingleRecordingConfiguration().save(file_path=configuration_path)

        result = CliRunner().invoke(
            cli=cindra_cli,
            args=["run", "--input-path", str(configuration_path), "--register-device", "-1"],
        )

        assert result.exit_code == 2
        expected_message = (
            "Unable to run the single-recording pipeline. The --register-device option must name a zero-based CUDA "
            "device index, but encountered -1."
        )
        assert re.search(error_format(expected_message), result.output) is not None

    def test_index_reaches_the_pipeline(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verifies that the named device travels to the pipeline entry point as its registration device."""
        configuration_path = tmp_path / "configuration.yaml"
        configuration = SingleRecordingConfiguration()
        configuration.file_io.output_path = tmp_path / "output"
        configuration.save(file_path=configuration_path)
        observed: list[dict[str, Any]] = []
        monkeypatch.setattr(
            target=cli, name="run_single_recording_pipeline", value=lambda **kwargs: observed.append(kwargs)
        )

        result = CliRunner().invoke(
            cli=cindra_cli,
            args=["run", "--input-path", str(configuration_path), "--register-device", "1"],
        )

        assert result.exit_code == 0
        assert observed[0]["registration_device"] == 1

    def test_omitted_option_registers_on_the_host_cpu(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verifies that omitting the option leaves the pipeline registering every plane on the host CPU."""
        configuration_path = tmp_path / "configuration.yaml"
        configuration = SingleRecordingConfiguration()
        configuration.file_io.output_path = tmp_path / "output"
        configuration.save(file_path=configuration_path)
        observed: list[dict[str, Any]] = []
        monkeypatch.setattr(
            target=cli, name="run_single_recording_pipeline", value=lambda **kwargs: observed.append(kwargs)
        )

        result = CliRunner().invoke(cli=cindra_cli, args=["run", "--input-path", str(configuration_path)])

        assert result.exit_code == 0
        assert observed[0]["registration_device"] is None

    def test_option_is_rejected_for_a_multi_recording_configuration(self, tmp_path: Path) -> None:
        """Verifies that naming a device for a pipeline running no stage on one errors before the run starts."""
        configuration_path = tmp_path / "configuration.yaml"
        MultiRecordingConfiguration().save(file_path=configuration_path)

        result = CliRunner().invoke(
            cli=cindra_cli,
            args=["run", "--input-path", str(configuration_path), "--register-device", "0"],
        )

        assert result.exit_code == 2
        expected_message = (
            "Unable to run the multi-recording pipeline. The --register-device option names the CUDA device the "
            "single-recording pipeline registers its planes on, and no multi-recording stage runs on a device."
        )
        assert re.search(error_format(expected_message), result.output) is not None


class TestErrorReporting:
    """Tests the reporting of command failures through the console."""

    def test_library_error_is_reported_without_a_traceback(self) -> None:
        """Verifies that an exception raised by a command body is reported instead of reaching the interpreter."""

        @click.command("fail")
        @report_command_failure
        def _fail() -> None:
            """Raises a library error."""
            message = "The probe failed."
            raise RuntimeError(message)

        result = CliRunner().invoke(cli=_fail, args=[])

        assert result.exit_code == 0
        assert result.exception is None
        assert "Traceback" not in result.output

    def test_missing_configuration_file_is_reported(self, tmp_path: Path) -> None:
        """Verifies that a run against an absent configuration file reports a message instead of a traceback."""
        result = CliRunner().invoke(cli=cindra_cli, args=["run", "--input-path", str(tmp_path / "absent.yaml")])

        assert result.exit_code == 0
        assert result.exception is None
        assert "Traceback" not in result.output

    def test_usage_error_from_a_body_passes_through(self) -> None:
        """Verifies that a usage error a command body raises keeps Click's banner and exit status."""

        @click.command("fail")
        @report_command_failure
        def _fail() -> None:
            """Raises a usage error."""
            message = "The probe rejected its argument."
            raise click.UsageError(message)

        result = CliRunner().invoke(cli=_fail, args=[])

        assert result.exit_code == 2
        assert "The probe rejected its argument." in result.output

    def test_malformed_option_still_exits_two(self) -> None:
        """Verifies that Click parameter validation runs ahead of the wrapped body and keeps its own exit code."""
        result = CliRunner().invoke(cli=cindra_cli, args=["configure", "--pipeline", "not-a-pipeline"])

        assert result.exit_code == 2


def _collect_commands(group: click.Group, path: str) -> dict[str, click.Command]:
    """Maps the full name of every command and subgroup below the group to its Click object."""
    commands: dict[str, click.Command] = {}
    for name, command in group.commands.items():
        commands[f"{path} {name}"] = command
        if isinstance(command, click.Group):
            commands.update(_collect_commands(group=command, path=f"{path} {name}"))
    return commands


def _configure(output_path: Path, name: str | None = None) -> Result:
    """Runs the 'configure' command against the output directory, optionally naming the generated file."""
    arguments = ["configure", "--pipeline", "single-recording", "--output-path", str(output_path)]
    if name is not None:
        arguments.extend(["--name", name])
    return CliRunner().invoke(cli=cindra_cli, args=arguments)
