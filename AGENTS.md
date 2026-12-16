# Agent rules

Shared rules for every coding agent in this repo (Claude Code, the Grok terminal, Grok Build). `CLAUDE.md` only imports this file, so edit the rules here.

## What this is

Boann, a 2-D flood engine (ACC, FV1/FV2/DG2, sub-grid solvers) with Metal and OpenCL kernels and a CPU build. Python package in `boann/`, tests in `tests/`.

## Build and test

- `pip install numpy scipy`
- `python tests/run_tests.py` runs the suite. CI shards it with `--shard N/3`. `python tests/run_tests.py opencl` runs the OpenCL tests; `python tests/run_tests.py test_package` checks the package.
- Some tests need GDAL. CI runs those on Linux with the system GDAL.

## Branches and pull requests

- Never commit to `main` or push to it. Every change lands through a pull request that PierreD reviews. Don't merge pull requests yourself.
- The folder you are working in picks your branch prefix:
  - `C:\Workspaces\agents\claude\...` uses `claude/<task>`
  - `C:\Workspaces\agents\grok-bot\...` uses `grok-bot/<task>`
  - `C:\Workspaces\agents\grok-build\...` uses `grok-build/<task>`
  - Cloud Grok Build sessions keep the `cursor/...` branch names they are given.
- Start each task from fresh `main`: `git fetch origin` then `git switch -c <prefix>/<task> origin/main`.
- Push when a piece of work is done: `git push -u origin <branch>`. Work that is only on the PC is not backed up.
- Stay in your own folder. Don't edit `C:\Workspaces\localrepo` (it stays on `main` as the source for the worktrees) or another agent's folder.

## Hygiene

- Don't commit secrets, credentials, build output, or `__pycache__` / `.pyc` files.
- Run the tests that cover what you changed before you push, and say in the pull request what you ran.
