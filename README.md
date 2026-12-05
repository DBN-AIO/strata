# DBN-AIO fork of Strata

This is DBN-AIO's fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), the local AI engine and app described below the line. All credit for Strata goes to Niko1221 and the Strata contributors. We keep this fork to work on one thing: **remote experts**, which spread one large model across several computers on a local network.

## At a glance

| Question | Answer |
|---|---|
| Upstream | https://github.com/Niko1221/Strata (MIT) |
| Where we work | The DBN-AIO Forgejo forge. This GitHub repo, `DBN-AIO/strata`, is the public mirror. |
| What `main` is | A copy of upstream `main` as of 2026-11-02 (release 0.2.10). We make no commits to it. |
| What we add | Expert servers and a conductor that talks to them: `--expert-server`, `--remote-experts` |
| Where our work is | The `remote-experts` branch and the branches listed below |
| License | MIT, same as upstream. The `LICENSE` file is unchanged. |
| Last commit on our work | 2026-11-25 (`remote-experts`) |

## What we add

Strata normally runs a Mixture-of-Experts model on one computer. With remote experts, some of the model's layers have their experts served by other computers. Only small activation blocks and result rows cross the network. The weights stay where they are.

| Piece | What it is |
|---|---|
| Expert server | `strata --expert-server --listen ADDR:PORT --serve-layers A-B ...` serves the experts of layers A to B |
| CPU-only expert server | `strata-expert-server`: the same server with no GPU and no CUDA, built with `-DSTRATA_ENABLE_CUDA=OFF` |
| Conductor | The normal Strata command plus `--remote-experts HOST:PORT=A-B[,HOST2:PORT=C-D]` |
| GPU expert server | `--expert-server-gpu` keeps the served experts in video memory of helper GPUs |
| Windows server | `strata-expert-server.exe`, built with MSVC, serves a Linux conductor |
| Security | A shared secret in `STRATA_EXPERT_TOKEN` (HMAC handshake). A server refuses a non-loopback address without a token of 16 or more characters. For a trusted local network only. |
| Planner | `tools/remote_experts_plan.py` turns a host list into the exact server and conductor commands (branch `claude/strata-remote-plan`) |
| Guard | `tools/check_no_homelab.py` fails a change that adds private addresses or site-specific names to this public repo |

If an expert server goes down, the conductor computes those experts itself and reconnects later. The text it generates is the same either way for the CPU server. The GPU server rounds differently, so its text can differ.

Read `docs/REMOTE_EXPERTS.md` on the `remote-experts` branch first. It has the design, every flag, the security notes, the wire protocol and measured runs. `docs/DEEPSEEK41_SPLIT.md` and `docs/QWEN_MAX.md` on the later branches cover DeepSeek-V4.1-Flash and Qwen3.8-Max.

## Branches

Only `main` and `remote-experts` are meant for general use. The rest are work in progress.

| Branch | What it holds |
|---|---|
| `main` | Upstream, unchanged |
| `remote-experts` | The integrated work: expert server, conductor, hardening, CI socket probe, the guard. Start here. |
| `remote-experts-hardening` | The first two commits: the feature, then a hardening review |
| `cpu-only-build` | The CPU-only expert server and a Linux CPU-only CI build |
| `windows-expert-server` | Windows (MSVC) build of the expert server |
| `claude/strata-pr1-hardening` | Pack bounds checks; fail closed on a token downgrade; scrub of site-specific text |
| `claude/strata-small-hardening` | Random nonce from the OS, no test hooks in release builds, strict flag parsing, token length |
| `claude/strata-ci-probe-limits` | Per-source handshake cap, idle and slow-sender limits, a socket probe in CI |
| `claude/strata-remote-plan` | The host planner and its tests |
| `max2/cpu-server-identity` | Server sets model identity and top-k so a hardened conductor accepts it |
| `dsv41-remote-experts` | DeepSeek-V4.1-Flash split across hosts; GPU expert server; prompt path through the servers; request pipelining |
| `max2/b2-gpu-experts`, `max2/b3-prefill-net`, `max2/b5-pipelining` | The B2 (GPU experts), B3 (prompt path) and B5 (pipelining) steps, one per branch |
| `max2/s1-dspark-split` to `max2/s7-chunked-prefill` | Numbered slices: S1 DSpark drafter in the split layout, S2 GPU experts, S3 popularity-aware placement, S4 conductor computes its own experts while servers answer, S5 prompt through the servers, S6 NVMe-first storage tiers, S7 chunked prefill |
| `max2/sm120-build` | Build scripts for a Blackwell (sm_120) GPU expert server |
| `max2/ci-tmpdir` | CI scratch files go to a disk directory, not the runner's small temp space |
| `qwen-max-shapes` | Remote experts for the `qwen35moe` shape, a synthetic Max-shaped model, a geometry tool |
| `rc/0.1.30` | An old upstream release-candidate line, kept as a reference |

The branches are not a straight line. Most grew from the same first commits, and some were merged into each other. `remote-experts` is the reviewed, cleaned tip; the slice branches were made earlier and are not all merged into it. Use `git log origin/main..<branch>` to see exactly what a branch adds to upstream.

## Try it

Build and run commands are in `docs/REMOTE_EXPERTS.md` on the `remote-experts` branch. In short, from that branch:

```sh
# a server host with no GPU (x86-64 Linux)
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF
cmake --build build-cpu --target strata-expert-server -j8
export STRATA_EXPERT_TOKEN=<16 or more random characters>
strata-expert-server --pack PACK --native SHARD1.gguf --expert-server --listen 192.0.2.10:7840 --serve-layers 38-43

# the conductor: your usual Strata command plus
strata ... --remote-experts 192.0.2.10:7840=38-43
```

The addresses above are documentation examples. Use your own, set the same token on both sides, and firewall the server port to the conductor only. Do not expose an expert server to the internet.

Building and installing Strata itself is unchanged: see `docs/SOURCE_INSTALL.md` and the upstream README below.

## How changes land

Work happens on the forge. Changes arrive as a branch and a pull request into `remote-experts` (or the branch they extend), with review before merge. The `main` branch only follows upstream. Anything that is good for everyone is better sent to upstream at Niko1221/Strata. This GitHub repo is a mirror, so please open issues and pull requests for upstream's features there.

A change that adds a private address or a site-specific name is refused by `tools/check_no_homelab.py`.

## License

MIT. See `LICENSE`: "Copyright (c) 2026 Niko1221 and the Strata contributors". Our additions are offered under the same license. Third-party code under `third_party/` keeps its own licenses.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="apps/host/public/brand/strata-lockup-dark.svg">
    <img src="apps/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeekV4.1-Flash-1017</b></summary>

In the **desktop app** and the **Terminal**. What does not fit in memory is read from your SSD, so it needs a lot of free
disk space.

| Set (ISTA-DAS) | Download | Free disk needed |
| --- | ---: | ---: |
| 1.75 bpw | 239 GB | about 245 GB |
| 2.00 bpw | 257 GB | about 265 GB |
| 2.25 bpw | 274 GB | about 280 GB |
| ISTA-DAS Coder (half of the experts removed) | 191 GB | about 197 GB |

Runs on NVIDIA RTX 30, 40 and 50 series (Windows and Linux), AMD Radeon AI PRO R9700 (Linux), AMD Ryzen AI Max — Strix Halo
(Windows), and Apple Silicon Macs with 64 GB or more, text only ([Mac](docs/DEEPSEEK_MAC.md)). Setup downloads the files and the DeepSeek engine, then starts the model.

```sh
strata launch --family deepseek41 --model ist-das-2.00bpw --plan
```

Measured with the 2.00 bpw set on Strata 0.2.5 (Strix Halo: 0.2.7). Output is the speed of the answer, prompt is how fast Strata reads your input.

| Hardware | Output | Prompt |
| --- | ---: | ---: |
| RTX 5070 12 GB, 64 GB RAM | 4 to 6 tokens/s | about 110 tokens/s (4K) |
| RTX 3060 12 GB, 46 GB RAM | 9 to 11 tokens/s | about 155 tokens/s (4K) |
| 1x Radeon AI PRO R9700, 251 GB RAM | 21 to 25 tokens/s | 320 to 360 tokens/s (8K) |
| 4x Radeon AI PRO R9700 | 74 to 77 tokens/s | 400 to 450 tokens/s (8K) |
| Ryzen AI Max+ 395 (Strix Halo), 128 GB unified | 19 to 21 tokens/s (code), 11 (chat) | 87 tokens/s (4K), 125 tokens/s (8K) |

[Memory, disk and details](docs/DEEPSEEK41.md) · [Release notes](https://github.com/Niko1221/Strata/releases)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.9-windows-x64-setup.exe` · `Strata-0.2.9-linux-x86_64.AppImage` · `Strata-0.2.9-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](CONTRIBUTING.md)

## Support Strata

**Help keep local AI open to everyone.** A coffee helps fund development and testing on more hardware.

<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

