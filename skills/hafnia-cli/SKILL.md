---
name: hafnia-cli
description: Use the `hafnia` command line to work with the Hafnia platform (Training-as-a-Service). Covers connecting to the platform with an API key, finding and downloading datasets, building dataset recipes, packaging trainers, launching training experiments, waiting for them, downloading models, logs and metrics, and diagnosing failed runs. Use when the user mentions Hafnia, hafnia experiments, datasets, recipes or trainer packages, or wants to automate any of it.
---

# Hafnia CLI

Requires `hafnia` 0.9.0 or later. Run `hafnia --version` first. If it is older, tell the user to upgrade
(`pip install -U hafnia`) before going on: the experiment download commands do not exist in 0.8.x.

Platform concepts (what TaaS is, environments, datasets, billing, trainer package structure) are documented at
https://hafnia.readme.io/docs/taas (docs home: https://hafnia.readme.io/docs/welcome-to-hafnia). Use them for
"what is X" questions. For exact flags, `hafnia <command> --help` is authoritative, and the
[CLI guide](https://github.com/milestone-hafnia/hafnia/blob/main/docs/cli.md) lists every option. Do not guess flags.

## Safety rules

- **The user holds the API key.** Never ask them to paste it into the chat, never run `hafnia profile create` with a
  key, never print or `cat` the config file. If a key was pasted anyway, do not use it and advise rotating it.
  Setup steps: [references/setup.md](references/setup.md).
- **Confirm before running** `hafnia dataset delete`, `hafnia recipe rm`, `hafnia profile rm`, `hafnia clear`
  (they delete things) and `hafnia experiment create` (it consumes compute). Say what will happen: for an
  experiment, the environment, the dataset or recipe, and the trainer.
- Only `hafnia experiment ls` has `--format jsonl`. Other `ls` commands print tables, and tables are cut off
  (names, ids) in a narrow terminal: run them with `COLUMNS=250` in the environment.
- On Windows, set `PYTHONUTF8=1` in the environment when output is piped or captured. Without it, commands that
  print folder trees or tables (such as `trainer view-zip`) can crash with a `UnicodeEncodeError`.

## Command map

| Group | Commands |
|---|---|
| connect | `configure` (interactive, the user runs it), `clear`, `profile ls / active / use / create / rm` |
| `dataset` | `ls` find datasets, `download` get one locally, `delete` |
| `recipe` | `create` upload a recipe from a JSON file, `ls`, `rm` |
| `trainer` | `create-zip` and `view-zip` check a package locally, `create` upload, `update`, `ls` |
| `experiment` | `environments` list compute, `create` launch, `ls` find and poll, `download-model`, `download-logs`, `download-info`, `download-metrics` |
| `runc` | `build-local`, `launch-local`, `build`: run a trainer in Docker on this machine |

Details by area: [setup](references/setup.md), [datasets and recipes](references/data.md),
[trainers and experiments](references/training.md).

## Recipes

**Check the connection** (do this first in a new session):
```bash
hafnia --version
hafnia profile active
```
No active profile: follow [references/setup.md](references/setup.md).

**Find data and use it:**
```bash
hafnia dataset ls --search <text>
hafnia recipe ls
```
Use a dataset name directly, or a recipe (a saved dataset definition) with `hafnia experiment create --recipe <name>`.

**Run training and bring back the results:**
```bash
hafnia experiment environments
hafnia trainer create-zip <trainer-dir> --output trainer.zip
hafnia trainer view-zip --path trainer.zip
hafnia experiment create --name <unique-name> --dataset <dataset> --trainer-path <dir> --environment <env>
hafnia experiment ls --format jsonl --search <unique-name>
hafnia experiment download-model <experiment-id>
hafnia experiment download-logs <experiment-id>
hafnia experiment download-info <experiment-id>
hafnia experiment download-metrics <experiment-id>
```
There is no `status` or `wait` command: poll `experiment ls --format jsonl --search <name>` every 30-60 seconds
and read `state` until it is terminal. States, polling and failure diagnosis:
[references/training.md](references/training.md).

## Known gaps

- No `experiment status`, `wait`, `cancel` or `resume` in the CLI: poll with `ls`.
- The experiment outputs archive and checkpoints cannot be downloaded through the CLI. Say so instead of searching.
- `dataset ls`, `recipe ls` and `trainer ls` have table output only.
