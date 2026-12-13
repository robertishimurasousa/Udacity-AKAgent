# Udacity AKAgent

Use English for project contributions. Run Python, dependency installs and checks inside this repository's Dev Container. Keep the main project and the lesson dependencies separate.

From the host, run these commands at the repository root. On macOS, the VS Code extension also provides the CLI in `$HOME/Library/Application Support/Code/User/globalStorage/ms-vscode-remote.remote-containers/cli-bin`.

```sh
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . python -B validate_submission.py
```

Inside the container, use `python` for UDA-Hub and `$HOME/.venvs/akagent-lessons/bin/python` for the lessons. Reapply dependency changes with `bash .devcontainer/setup.sh`.

The validator runs the setup notebooks and regression tests in a temporary copy. Running the setup notebooks directly replaces the demo databases. Use synthetic data and keep credentials in the ignored local `.env`. Run live provider checks only when requested.
