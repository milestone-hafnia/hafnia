# Datasets and recipes

A **dataset** is a named dataset on the platform. A **recipe** is a saved, reusable definition of a dataset: which
datasets to start from and which operations to apply (shuffle, filter, remap classes, split). A recipe is not a
copy of the data: it is built when it is used, including inside an experiment on the full dataset.
Concepts: https://hafnia.readme.io/docs/taas.

## Datasets

```bash
hafnia dataset ls --search <text> --ordering -created_at --limit 20
hafnia dataset download <dataset-name> --version <x.y.z> --destination <dir>
```

- `ls` prints a table. There is no JSON output: read the table.
  `--visibility public|organization` filters. The default limit is 10: raise `--limit` when searching.
- `download` takes the dataset **name**. Without `--version` it takes the latest. Without `--destination` it writes
  to `.data/datasets/<dataset_name>` under the current directory. `--force` downloads again.
- Datasets can be large: say so and confirm the destination before downloading.
- `hafnia dataset delete <dataset-name>` deletes a dataset from the platform. Confirm with the user first, keep the
  default `--interactive`, and do not pass `--no-interactive` without their explicit go-ahead.

## Recipes

```bash
hafnia recipe ls --search <text>
hafnia recipe create <path-to-recipe.json> --name <recipe-name>
hafnia recipe rm --name <recipe-name>
```

- A recipe is a JSON file. It is created with the Python SDK (`DatasetRecipe` ... `as_json_file`); see the
  repository `docs/dataset_recipe.md`. The CLI only uploads, lists and removes recipes: it does not author them.
- `recipe rm` takes `--id` or `--name`. List the matches first, show the user what will be removed, and wait for
  confirmation.

## Using them in an experiment

`hafnia experiment create` needs exactly one dataset identifier:

| Option | Use |
|---|---|
| `--dataset <name>` | Train on a platform dataset directly |
| `--recipe <name>` | Train on a recipe, by name |
| `--recipe-id <id>` | Train on a recipe, by id (use when names are not unique) |

Full launch flow and polling: [training.md](training.md).
