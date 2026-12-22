# MSA: architecture of this fork

Checked on 2026-12-21 against `main` at `63390cf4`, `remote-experts` at `f60680d7` and `remote-experts-hardening` at `362702c0`.

## What it is

A fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), a local AI engine and app (MIT license, unchanged). The fork exists for one feature, **remote experts**: some layers of a Mixture-of-Experts model have their experts computed by other computers on a local network.

`main` is upstream release 0.2.10 (2026-11-02, commit `ffa80d73`) plus documentation commits. It does not contain remote experts. That work is on the branches.

| Branch | What it holds |
|---|---|
| `main` (default) | Upstream 0.2.10, the fork notes in `README.md`, this file |
| `remote-experts` | The feature, as one commit on top of the README commit: expert server, conductor, DeepSeek split, GPU experts. Start here |
| `remote-experts-hardening` | An earlier, smaller form of the feature with a hardening review, as one commit |

## Parts and where each runs

| Part | What it is | Where it runs |
|---|---|---|
| `src/`, `include/`, `CMakeLists.txt` | The C++ / CUDA / HIP engine | The user's computer |
| `strata.py`, `strata_cli/`, `strata_control/`, `serve/`, `setup.sh`, `START-HERE.bat` | Setup, terminal interface and server | The user's computer |
| `apps/` | Desktop app and its web interface | The user's computer |
| Conductor (`remote-experts`) | The normal engine started with `--remote-experts` | The main computer |
| `strata-expert-server` (`remote-experts`) | Expert server that needs no GPU | Helper computers |
| `tools/check_no_homelab.py` (`remote-experts`) | Refuses private addresses and site-specific names in added lines | CI, or by hand |

The fork has no hosted service.

## How to build

`main`, from a source checkout (`docs/SOURCE_INSTALL.md`): `./setup.sh` on Linux and macOS, `START-HERE.bat` on Windows.

`remote-experts`, CPU only, as its Linux workflow does it:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON
cmake --build build-cpu -j8
```

Flags for running servers and the conductor: `docs/REMOTE_EXPERTS.md` on `remote-experts`.

Not verified: no build was run while writing this file.

## How to test

`main`:

```sh
python -m pytest tests/terminal
( cd apps/host && npm test )
```

Setup tests are the `tools/test_setup_*.py` scripts.

`remote-experts`, after the CPU build:

```sh
ctest --test-dir build-cpu --output-on-failure -E '^isa_guard_check$'
python3 tools/dsv41/synthetic_split_test.py build-cpu --tmp build-cpu/synthetic-tmp
python3 tools/test_check_no_homelab.py
python3 tools/check_no_homelab.py --base origin/main
```

Workflows run on the GitHub copy. On 2026-12-21 the heads of all three branches had no check results, so treat them as not tested by CI.

Not verified: no tests were run while writing this file.

## How to release

This fork publishes no releases. The built-in updater reads upstream's release feed (`DEFAULT_FEED` in `strata_cli/update_cmd.py`), so an update installs an upstream build, which does not contain this fork's work. Run remote experts from a source build.

## Security

For a trusted local network only. The protocol is plain TCP and is not encrypted. Set `STRATA_EXPERT_TOKEN` to the same random value of 16 or more characters on both ends. The server refuses a non-loopback address with no token, unless `STRATA_EXPERT_ALLOW_NO_TOKEN=1` is set. The code on `remote-experts` does **not** check how long the token is. `README.md` on the `remote-experts` branch still says a shorter token is refused. Firewall the server port to the conductor.

## How to recover

- A clone of the GitHub copy holds the three branches. `git checkout remote-experts` and build.
- `remote-experts` is a single commit, so it can be re-applied with `git cherry-pick f60680d7`.
- Upstream code and releases can be fetched again from Niko1221/Strata.

Not verified: whether that commit applies cleanly to current upstream.

## What is unfinished

- Upstream's latest release on 2026-12-21 was v0.2.37. This fork is still on 0.2.10.
- `docs/REMOTE_EXPERTS.md`, "Next steps": 16-bit hidden states on the wire, and GPU expert servers on newer (sm_120) cards, a fourth helper card and spare memory on the conductor's card.
- DeepSeek split (`docs/DEEPSEEK41_SPLIT.md`): the engine had not been run on real weights.
- No Windows CI for the expert server. `isa_guard_check` is excluded from the Linux run.
- The "CI" section of `docs/REMOTE_EXPERTS.md` describes a self-hosted runner; the workflow on the branch uses `ubuntu-latest`.
- `README.md` lists a CI socket probe on `remote-experts`; the workflow there has no such step.

## Keeping this file true

Change the code, change this file in the same pull request. No automated check enforces this.
