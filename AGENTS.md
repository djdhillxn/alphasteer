# Working conventions

- Treat this directory as an independent repository. The submitted proposal and midterm slides are `../assets/project_proposal_final.pdf` and `../assets/midterm_ppt_final.pdf` (slides 1–21 were presented); older research notes are background. Runtime code must remain self-contained in this repository.
- Work one small, runnable step at a time. Do not create empty modules for future features.
- Keep related code together in a few files directly under `src/`. Add a folder or split a file only when it makes the code easier to follow; do not add an intermediate package directory.
- Keep configuration files directly under `configs/`, without subfolders. Our own commands read plain JSON with Python's `json` and `argparse`. RL runs on verl's trainer and is configured the verl way: Hydra YAML files `configs/rl_*.yaml` that extend verl's `ppo_trainer`. Do not use Hydra or OmegaConf anywhere else in our code. Put experiment choices in configuration rather than hard-coding the current proposal.
- Use Conda (environment `alphasteer`) and `python -m pip` with `requirements.txt`. Do not introduce uv, lockfiles, or `pyproject.toml`.
- Use verl for training infrastructure and reuse PyTorch, Hugging Face, and other established libraries. Import and use PyTorch directly where needed; never add lazy PyTorch loading or pure-Python tensor fallbacks. Keep the research-specific behavior readable in our own code; avoid duplicate implementations and unnecessary wrappers.
- Write ordinary Python without type annotations, `typing` imports, or `from __future__ import annotations`.
- Keep the code concise and forward-looking. Delete dead code, unused options, and compatibility paths for old runs; an old run is read by checking out its recorded commit. Comment the important mathematical and design decisions, and keep comments accurate when the code changes.
- Provenance is a record, never a gate: save Git state, configs, and identities, but do not refuse to run or resume because code or checksums changed.
- Do not add test files, test frameworks, or notebooks unless requested. Check changes with small direct executions and report what actually ran.
- Keep the README limited to setup and usage. Repository docs (README, these conventions, `DATASETS.md`) live here; project notes, plans, VM setup (`GCP.md`) and the ordered completion checklist (`PROGRESS.md`) live in `../markdowns/` in the private parthenon repository. Link instead of repeating material.
- Update the checklist after each completed step. Distinguish working code from proposed work and GPU behavior that has not been verified.
- Collect student baselines on the training pool (DeepForge), grade them, and derive steering examples from failed trajectories. Evaluation benchmarks (FRAMES, BrowseComp, GAIA) stay out of training. Keep original records, IDs, answers, and source splits intact.
- Keep datasets, model weights, generated runs, and credentials out of Git. Supply credentials through environment variables, not experiment configuration.
- Markdown documents are tracked in Git; keep them current when the code they describe changes. Use Git push/clone for transferring code to GCP; transfer generated runs separately because they are ignored. Keep the two requirements files: the GPU file includes the base file.
