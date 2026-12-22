# Setup: connect the CLI to the Hafnia platform

The CLI needs an API key and the platform URL. The **user** provides the key. The agent never sees or handles it.

## 1. Check the current state

```bash
hafnia --version
hafnia profile active
```

`profile active` prints the active profile. With none, it says no active profile is configured: continue below.
`hafnia profile ls` lists all profiles, and `hafnia profile use <name>` switches (useful with several organisations).

## 2. Get an API key (the user does this)

The user signs in to the Hafnia platform (https://hafnia.milestonesys.com/) and creates an API key for
Training-aaS there. Install and usage guide: https://hafnia.readme.io/docs/hafnia-sdk-and-cli. Some commands need a key with
the Training service: `download-info` and `download-metrics` require it. If one of them is rejected for
permission reasons, tell the user to create a key that includes it.

## 3. Connect (the user does this, in their own terminal)

```bash
hafnia configure
```

It asks for a profile alias, the API key (hidden input), the platform URL (the default is correct for the public
platform) and whether to keep the key in the system keychain. Tell the user to run it themselves. In Claude Code
they can type `!hafnia configure` in the prompt: it runs in their terminal and the agent does not read the key.

Never use `hafnia profile create <key>`: the key would land in shell history and in this conversation.

## 4. Verify

```bash
hafnia profile active
hafnia experiment environments
```

`experiment environments` is a read-only call that needs a working key. If it lists environments, setup is done.

## Automation and CI

Set both environment variables, and the CLI uses them instead of any config file:

| Variable | Meaning |
|---|---|
| `HAFNIA_API_KEY` | The API key. Store it in the CI secret store, never in the repository |
| `HAFNIA_PLATFORM_URL` | The platform URL. Required together with the key |
| `HAFNIA_PROFILE_NAME` | Optional profile name, default `default` |

With these set there is no need to run `hafnia configure`. Commands that need the CLI non-interactively:
`hafnia experiment create`, `ls`, `download-*` need no prompts. `hafnia dataset delete` asks for confirmation unless
`--no-interactive` is given: do not pass it without the user's go-ahead.

## Remove configuration

`hafnia profile rm <name>` removes one profile, `hafnia clear` removes all stored configuration. Both need the
user's confirmation first.
