"""Checks that the agent Skill in `skills/hafnia-cli/` stays true to the CLI.

Reads only the fenced code blocks, links and frontmatter of the Skill's Markdown files. It does not judge prose,
and it never calls the platform. A line in a code block that starts with `hafnia ` is resolved against the click
command tree: the words are matched to (sub)commands until the first word that is not a command (an argument or a
`<placeholder>`), then every `-x` / `--xxx` option on that line must exist on the resolved command.
"""

import re
import shlex
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import click
import pytest
import yaml

from hafnia_cli.__main__ import main

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skills" / "hafnia-cli"
SKILL_FILE = SKILL_DIR / "SKILL.md"
ALLOWED_FRONTMATTER_KEYS = {"name", "description", "license", "compatibility", "metadata"}
MAX_DESCRIPTION_CHARS = 1024

FENCE = re.compile(r"^```[\w-]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def skill_files() -> List[Path]:
    return sorted(SKILL_DIR.rglob("*.md"))


def hafnia_lines(text: str) -> Iterator[str]:
    """Yield each `hafnia ...` command from fenced code blocks, joining backslash-continued lines."""
    for block in FENCE.findall(text):
        joined = block.replace("\\\n", " ")
        for line in joined.splitlines():
            line = line.strip()
            if line.startswith("hafnia "):
                yield line


def resolve(line: str) -> Tuple[click.Command, List[str]]:
    """Return the deepest command the words resolve to, and the remaining words."""
    words = shlex.split(line, comments=True)[1:]
    command: click.Command = main
    while words and isinstance(command, click.Group):
        child = command.commands.get(words[0])
        if child is None:
            break
        command, words = child, words[1:]
    return command, words


def option_takes_value(command: click.Command) -> Dict[str, bool]:
    """Map every option string of `command` to whether it consumes the next word."""
    options = {"--help": False}
    for param in command.params:
        if not isinstance(param, click.Option):
            continue
        takes_value = not (param.is_flag or param.count)
        for opt in [*param.opts, *param.secondary_opts]:
            options[opt] = takes_value
    return options


def unknown_options(command: click.Command, words: List[str]) -> List[str]:
    """Options in `words` that `command` does not have. The word after a value option is its value, not an option."""
    options = option_takes_value(command)
    unknown: List[str] = []
    skip_next = False
    for word in words:
        if skip_next:
            skip_next = False
            continue
        if not re.match(r"^--?[A-Za-z]", word):
            continue
        name = word.split("=")[0]
        if name not in options:
            unknown.append(name)
        elif options[name] and "=" not in word:
            skip_next = True
    return unknown


def test_frontmatter() -> None:
    text = SKILL_FILE.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter on line 1"
    frontmatter = yaml.safe_load(text.split("---\n")[1])
    assert frontmatter["name"] == "hafnia-cli" == SKILL_DIR.name
    description = frontmatter.get("description", "")
    assert description.strip(), "description must not be empty"
    assert len(description) <= MAX_DESCRIPTION_CHARS
    unexpected = set(frontmatter) - ALLOWED_FRONTMATTER_KEYS
    assert not unexpected, f"frontmatter keys not accepted by claude.ai upload: {sorted(unexpected)}"


@pytest.mark.parametrize("path", skill_files(), ids=lambda p: str(p.relative_to(SKILL_DIR)))
def test_relative_links_resolve(path: Path) -> None:
    for target in LINK.findall(path.read_text(encoding="utf-8")):
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            continue
        file_part = target.split("#")[0]
        assert (path.parent / file_part).resolve().exists(), f"{path.name}: broken link {target}"


@pytest.mark.parametrize("path", skill_files(), ids=lambda p: str(p.relative_to(SKILL_DIR)))
def test_commands_and_options_exist(path: Path) -> None:
    problems: List[str] = []
    for line in hafnia_lines(path.read_text(encoding="utf-8")):
        command, rest = resolve(line)
        if command is main and rest and not rest[0].startswith("-") and not rest[0].startswith("<"):
            problems.append(f"unknown command in: {line}")
            continue
        problems.extend(
            f"option {token} not on `{command.name}` in: {line}" for token in unknown_options(command, rest)
        )
    assert not problems, "\n".join(problems)


def test_skill_has_commands_to_check() -> None:
    """Guards the guard: if the extraction finds nothing, the other tests pass for the wrong reason."""
    assert sum(len(list(hafnia_lines(p.read_text(encoding="utf-8")))) for p in skill_files()) > 10


def test_every_command_group_is_mentioned() -> None:
    text = SKILL_FILE.read_text(encoding="utf-8")
    missing = [name for name in main.commands if not re.search(rf"`(hafnia )?{re.escape(name)}\b", text)]
    assert not missing, f"SKILL.md does not mention CLI command group(s): {missing}"
