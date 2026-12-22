# Trainers and experiments

An **experiment** is one training run on the platform: a dataset or recipe, a trainer package (your training code),
and an environment (the compute). Concepts: https://hafnia.readme.io/docs/taas.

## Trainer packages

A trainer package is a folder with training code. Check it locally before launching:

```bash
hafnia trainer create-zip <trainer-dir> --output trainer.zip
hafnia trainer view-zip --path trainer.zip
```

- Some files are blocked from packages (for example `.venv/` and `tests/`), because they slow the platform's security
  scan. The CLI reports them. Fix the package instead of passing `--allow-blocked-files`, which exists but is not
  recommended.
- Upload once and reuse: `hafnia trainer create <trainer-dir> --name <name> --description <text>`, then `hafnia
  trainer ls` for the id. `hafnia trainer update <id>` changes metadata or content.
- `experiment create --trainer-path <dir>` packages and uploads in one step. `--trainer-id <id>` reuses an upload.
- The command that runs inside the job is `--cmd` (default `python scripts/train.py`).

## Launch

```bash
hafnia experiment environments
hafnia experiment create --name <unique-name> --dataset <dataset> --trainer-path <dir> --environment <env> --cmd "python scripts/train.py"
```

`environments` lists compute options. Without `--environment`, the first one the platform returns is used. Show the
user the environment, the dataset or recipe, and the trainer, say that this consumes compute, and wait for their
confirmation. `create` prints the new experiment's `ID`: keep it, you need it for every download. Give every experiment a
**unique `--name`** so it can also be found again with `ls --search`. For a first run, use a small
dataset and the smallest environment. A launch rejected with 403 "requires a purchase" means the account has no
training access to that dataset: tell the user and choose another, do not retry.

## Wait

There is no `status` or `wait` command. Poll:

```bash
hafnia experiment ls --format jsonl --search <unique-name>
```

Each line is a JSON object with `id`, `name`, `state`, `created_at`, `description`. Read `state`. Poll every 30-60
seconds and tell the user the state when it changes. Do not poll faster. A first run is slow: in one minimal run
(small trainer, smallest environment) queueing and the image build took about 15 minutes, training 3 minutes, and
the whole run about 30. Tell the user to expect that, and do not treat a long `BUILD_*` or `*_QUEUED` state as a
failure. Short states can pass between two polls, so you may never see all of them.

### States

| Kind | States |
|---|---|
| Terminal, success | `EXPERIMENT_SUCCEEDED` |
| Terminal, failure | `INTERNAL_ERROR`, `BUILD_FAILED`, `DATA_FETCH_FAILED`, `CHECKPOINT_FETCH_FAILED`, `TRAINING_FAILED`, `VERIFICATION_FAILED` (every state ending in `_FAILED`) |
| Terminal, stopped | `CANCELED` |
| Not terminal | everything else, in rough order `NEW`, `EXPERIMENT_STARTED`, `BUILD_*`, `DATA_FETCH_*`, `CHECKPOINT_FETCH_*`, `TRAINING_QUEUED`, `TRAINING_IN_PROGRESS`, `TRAINING_COMPLETED`, `VERIFICATION_*`, `CANCELLATION_IN_PROGRESS` |

`TRAINING_COMPLETED` is **not** the end: verification still follows, so keep polling. A state not in this list is
not terminal while it keeps changing. If it does not change across two polls, report it to the user with the
experiment id.

## Download results

All write into `<output-dir>/<experiment name>_<experiment id>/` and print the written file path.
`-o, --output-dir` chooses the directory (default: the current directory).

| Command | Gives | Works when |
|---|---|---|
| `download-model <id>` | the trained model | only for `EXPERIMENT_SUCCEEDED`; otherwise it fails and names the state |
| `download-logs <id>` | all logs, `logs-<name>.jsonl` | any state, including running and failed |
| `download-info <id>` | `info-<name>.json`: platform record (state, error, command, cost) and the tracked run | any state; the run part is null with a note when training never started |
| `download-metrics <id>` | full metric history, `metrics-<name>.jsonl` | the experiment has a tracked run |

What you can read while it is still running:

- `download-logs` already returns the build output during `BUILD_*`, so it shows progress, not only failures.
- `download-info` has `experiment.state`, `experiment.status_headline` (a coarser phase such as `PREPARING`,
  `TRAINING`, `COMPLETED`), the `command`, `training_started_at`, `training_finished_at`, `training_duration_seconds`
  and `cost` (empty until training has run). `run` is null with a note about "no tracked run" until training starts:
  that is normal early on, and only means "failed before training" when the state is `*_FAILED`.
- Ignore `experiment.error` (it holds the text `['null']` when there is no error) unless the state is `*_FAILED`.
- After success the tracked `run.status` can still read `RUNNING`, and `download-metrics` can return 0 points when
  the trainer logged none. Trust `experiment.state` for whether the experiment finished.

`download-info` and `download-metrics` need an API key with the Training service. Downloading again overwrites the
files in the folder. Not downloadable: the experiment outputs archive and checkpoints.

## Diagnose a failed experiment

1. Poll until `state` is terminal. Note which `*_FAILED` it is: it says which phase failed (build, data fetch,
   training, verification).
2. `hafnia experiment download-info <id>`: read `experiment.state`, the error and the command that ran.
3. `hafnia experiment download-logs <id>`: read the last records before the failure.
4. Report to the user: the failing state, the error text, the last relevant log lines, and a proposed fix. Do not
   relaunch automatically: each launch costs compute.

## Run a trainer locally (Docker)

```bash
hafnia runc build-local <trainer-dir>
hafnia runc launch-local --dataset <dataset-name-or-local-path> "python scripts/train.py"
```

For testing a trainer on this machine before spending platform compute. `build-local` takes the trainer folder and
writes a `.state.json` that `launch-local` reads to find the image. The last argument is the command to run inside the
container. Needs Docker.
