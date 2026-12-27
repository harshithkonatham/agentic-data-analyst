# Roadmap

_As of 2026-12-14._

## Where the project stands

The project works and is well tested. The one thing to fix first is a broken CI build on `main`.

- **What it is:** a command-line tool (`analyst`) that hands a CSV to three Claude agents. A Planner writes a plan, an Analyst runs pandas and scikit-learn tools, and a Reviewer checks every finding against the numbers it cites. The result is `reports/report.md` with charts.
- **Size:** about 1,100 lines of Python 3.12, in 7 modules and 3 test files.
- **Tests:** 20 tests pass, with 97% coverage. Ruff lint is clean.
- **CI:** failing every week since mid-November. The cause is the pip-audit security scan, not the tests. It flags `opentelemetry-api` 1.45.1 (CVE-2026-126360, fixed in 1.45.2), which the `anthropic` package pulls in.
- **Work in flight:** none. There are no open pull requests, issues or TODO comments.

## What you can learn from it

The repo is a compact course in four skills: calling an LLM API, building agents, testing them, and shipping them with CI. The topics below run from easiest to hardest. Each one points to the file where you can see it working and gives a small exercise to try.

### APIs and agents

| # | Topic | What it means, plainly | Where to look | Try this |
| --- | --- | --- | --- | --- |
| 1 | Calling an API | An API is a door into another program. Your code sends a request (model, prompt, settings) over the internet and gets a response back. The `anthropic` package does the sending for you. | `agent.py`, the `_common()` settings | Run `analyst demo` with a key, then change `--effort` to `low` and compare the report. |
| 2 | API keys and secrets | The key proves who you are, so it is read from the `ANTHROPIC_API_KEY` environment variable and never written in code. | `cli.py`, the error message for bad credentials | Run without a key and read the error. Find where the code catches it. |
| 3 | Structured output | Instead of free text, Claude must answer in a shape you define with Pydantic. Your code then gets a typed object, not a paragraph to parse. | `models.py`, plus `plan()` and `review()` in `agent.py` | Add a `risk` field to `AnalysisPlan` and watch it appear in the plan. |
| 4 | Tool use | Claude cannot run pandas itself. It asks to call a named function, your code runs it, and the result goes back to Claude. The tool runner repeats this loop until Claude is done. | `build_tools()` and `analyse()` in `agent.py` | Add a small tool, such as `value_counts`, and see if the Analyst uses it. |
| 5 | Multi-agent design | Splitting the job into Planner, Analyst and Reviewer keeps each prompt short and lets one agent check another. | The three system prompts at the top of `agent.py` | Weaken the Reviewer prompt and see how many weak claims slip through. |
| 6 | Grounding against hallucination | Every number must come from a tool and carry an evidence ref, so a made-up number has nothing to cite. | `tools.py` and `workspace.py` | Read the report appendix and trace one finding back to its tool call. |
| 7 | Guardrails | An iteration cap, refusal handling and tool errors sent back to Claude keep a run from looping or crashing. | `max_iterations`, `_check()`, and `run()` inside `build_tools()` | Ask about a column that doesn't exist and watch Claude recover. |

### Data and machine learning

| # | Topic | What it means, plainly | Where to look | Try this |
| --- | --- | --- | --- | --- |
| 8 | Exploratory analysis with pandas | Profiling columns, missing values, correlations and group averages are the first questions any analyst asks of a dataset. | `tools.py` | Run the offline demo on a CSV of your own. |
| 9 | Baseline models | A random forest with 5-fold cross-validation gives an honest score with its spread, plus which features matter. | `train_baseline_model` in `tools.py` | Add a plain logistic regression and compare its score. |

### Testing and DevOps

| # | Topic | What it means, plainly | Where to look | Try this |
| --- | --- | --- | --- | --- |
| 10 | Testing with a fake client | The tests swap the real API for a fake one, so they are fast, free and give the same result every time. | `tests/conftest.py`, `tests/test_agent.py` | Write a test where the fake client returns a refusal. |
| 11 | Coverage | Coverage measures how much of the code the tests run. The build fails below 85%. | `pyproject.toml`, `[tool.coverage]` | Run `uv run pytest --cov` and read the missing lines. |
| 12 | Dependencies and lockfiles | `uv` installs packages. `uv.lock` pins every version, including packages your packages need, so every machine installs the same thing. | `pyproject.toml`, `uv.lock` | Run `uv tree` and find who pulls in `opentelemetry-api`. |
| 13 | Continuous integration (CI) | GitHub Actions runs a checklist on every push: lint, tests, security scans, then the demo. A red X means one step failed. | `.github/workflows/ci.yml` | Open the Actions tab on GitHub and find which step fails. |
| 14 | Security scanning | Bandit looks for risky code. pip-audit checks packages against known vulnerabilities (CVEs). Gitleaks looks for committed secrets. | The last steps of `ci.yml` | Fix the current pip-audit failure (see the next section). |
| 15 | Pinned actions and least privilege | Each GitHub Action is pinned to an exact commit, and the workflow can only read the repo. That blocks a tampered action from doing harm. | The `uses:` lines and `permissions:` in `ci.yml` | Explain why a commit hash is safer than a tag like `v4`. |

## What can be enhanced

The enhancements fall into three phases. Phase 1 fixes and hardens what exists, Phase 2 makes the agents measurable and cheaper, and Phase 3 adds features. Size is a rough guess: S is an afternoon, M is a few days, L is a week or more.

### Phase 1: fix and harden

| Enhancement | Why it matters | Where | Size |
| --- | --- | --- | --- |
| Bump `opentelemetry-api` to 1.45.2 in `uv.lock` (`uv lock --upgrade-package opentelemetry-api`) | Turns CI green again. It has been red since mid-November. | `uv.lock` | S |
| Add Dependabot for `uv` and GitHub Actions | Opens a pull request automatically when a dependency has a fix, so the same failure doesn't recur. | New `.github/dependabot.yml` | S |
| Store a finding's evidence as a list, not a comma-joined string | `review()` splits on `", "`, so a ref written with other spacing is silently lost. | `workspace.py`, `agent.py` | S |
| Say in the report when the Analyst hits the iteration cap | Today a run that stops at 25 steps looks the same as one that finished. | `analyse()` in `agent.py`, `report.py` | S |
| Record tokens used and cost per run | Shows what each run costs and which agent spends the most. | `agent.py`, `report.py` | S |

### Phase 2: measure and optimise

| Enhancement | Why it matters | Where | Size |
| --- | --- | --- | --- |
| Build an eval set of datasets with known answers | Lets you score agent runs against the offline baseline instead of judging reports by eye. Every later change can be checked against it. | New `evals/` folder | M |
| Run the Reviewer on a cheaper model, such as Claude Haiku, and compare verdicts | Cuts cost if the verdicts hold up. The eval set tells you whether they do. | `AnalysisTeam`, a `--reviewer-model` option | S |
| Use prompt caching for the dataset profile and system prompts | The same long prompt is resent on every tool loop step. Caching makes those repeats cheaper and faster. | `_common()` in `agent.py` | S |
| Handle large CSVs by sampling or reading in chunks | A large file is loaded whole into memory today. | `workspace.py` | M |

### Phase 3: new features

| Enhancement | Why it matters | Where | Size |
| --- | --- | --- | --- |
| Serve it as an MCP server | Other agents and Claude apps could request an analysis as a tool. | New `mcp_server.py` | M |
| Add tools for time series, outliers and statistical tests | Covers questions the current 8 tools can't answer, such as trends or whether a difference is significant. | `tools.py` | M |
| Package and release it with Docker and PyPI from CI | A good DevOps exercise: build once, publish on a tag, and anyone can install it. | `ci.yml`, a new release workflow | M |
| A small web UI, for example in Streamlit | Upload a CSV, ask a question and read the report in the browser. | New `app.py` | M |
| Read from SQL databases as well as CSVs | Closer to how data teams work. | `workspace.py`, a new data source layer | L |

## Suggested order

Work through the phases in order and learn the matching topics as you build each item. Move on only when a phase's gate is met.

| Phase | Learn | Build | Gate to move on |
| --- | --- | --- | --- |
| 1. Fix and harden | Lockfiles, CI, security scans, testing | Fix pip-audit, Dependabot, evidence list, iteration cap, cost tracking | CI green on `main` |
| 2. Measure and optimise | Structured output, tool use, evals, caching | Eval set, Haiku reviewer, prompt caching, large CSVs | Evals score each run |
| 3. New features | MCP, packaging, Docker, releases | MCP server, new tools, Docker and PyPI release, web UI, SQL sources | — |

The first step is the `opentelemetry-api` bump in `uv.lock`. It is about a five-minute change, it fixes CI, and it covers topics 12 to 14 in one go.
