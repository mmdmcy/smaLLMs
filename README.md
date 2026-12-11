# smaLLMs

A command-line tool that benchmarks small language models run locally through Ollama or LM Studio, and writes each run as inspectable files.

It targets small local models, not hosted frontier models. It runs on Python's standard library alone.


## Layout

- `smaLLMs.py`: The command-line entry point, with the subcommands listed under Use.
- `start.py`, `start.bat`: The launcher: it checks Ollama and LM Studio, then starts the terminal menu.
- `run_local_benchmarks.py`: The CLI for the Ollama-first benchmark pipeline.
- `src/`: The code: the model clients, the benchmark pipeline, the metrics, the exporter and the terminal menu.
- `config/`: The YAML files. `config.example.yaml` is the template; the others list models and benchmark settings.
- `tests/`: The unit tests, run by `test_everything.py`.
- `legacy/`: The older experimental evaluation stack, kept for reference. Not the maintained product surface.
- `portui/`, `portui.sh`, `portui.ps1`, `portui.cmd`, `.portui-runtime/`: The PortUI menu for this repository's commands.
- `docs/`: [Methodology](docs/METHODOLOGY.md), agent-harness findings, reasoning-effort findings, and the run-card format.


## Status

| Check                                      | Linux | macOS | Windows |
|--------------------------------------------|-------|-------|---------|
| `python3 test_everything.py` (87 tests)    | Y     | N     | N       |
| `python3 smaLLMs.py --help`                | Y     | N     | N       |
| A benchmark run against a live Ollama      | N     | N     | N       |
| `python3 start.py` (the launcher)          | N     | N     | N       |

N: not run there. The unit tests run on Linux with the standard library only. No model was called, so the benchmark runs and the dataset downloads were not run.


## Use

```sh
python3 start.py                                  # the launcher and terminal menu
python3 smaLLMs.py doctor                         # check the local runtimes
python3 smaLLMs.py discover                       # list the models found
python3 smaLLMs.py benchmarks                     # list the benchmarks
python3 smaLLMs.py quick --models MODEL --benchmarks gsm8k --samples 20
python3 smaLLMs.py status --json
python3 smaLLMs.py export --run-id RUN_ID --sync-dir DIR
```

The subcommands are `interactive`, `menu`, `doctor`, `setup`, `discover`, `discover-local`, `benchmarks`, `cache`, `run`, `local-run`, `quick`, `agent-harness`, `status` and `export`. Run `python3 smaLLMs.py --help` for their options. `--offline` refuses any dataset download and needs a warmed cache.

The benchmark datasets are downloaded from the Hugging Face dataset viewer on first use, and cached in a per-user folder outside the repository. Runs write sample-level JSON Lines artifacts. Generated runs and exports are ignored by git.


## Benchmarks

The runner supports 24 benchmarks, including `gsm8k`, `mmlu`, `mmlu_pro`, `math`, `aime_2024`, `aime_2025`, `arc_challenge`, `hellaswag`, `truthfulqa_mc1`, `bbh_boolean_expressions`, and the `mrcr_v2_8needle` and `graphwalks` long-context sets. The full list is printed by `python3 smaLLMs.py benchmarks`.


## Build

Nothing is compiled. The core needs Python 3.10 or newer and no packages. Optional analysis helpers are listed in `requirements-dev.txt`.

```sh
python3 test_everything.py
```


## License

MIT, see [LICENSE](LICENSE).
