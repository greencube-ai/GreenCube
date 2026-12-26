<p align="center"><img src=".github/greencube.png" alt="Run AI on your PC. Private, works offline, no limits, no account." width="860"></p>

# GreenCube: run AI on your PC

**Own your AI. Don't rent it.** Ask it anything, study, write emails, organise your files. Your chats stay on your computer.

### [Download for Windows](https://greencube.app/download) · [Download for Linux](https://greencube.app/download)

Install it and start asking. GreenCube looks at your PC, picks a model that fits and sets it up. You don't need an account, and it works without internet. A Mac version is on its way.

## What you can do with it

- **Chat** about anything, by typing or talking.
- **Study** from your own PDFs, with flashcards and quizzes.
- **Make** presentations, Word documents and pictures.
- **Sort out** your email and your folders. You see the plan before anything moves.
- **Code** with your own model in Claude Code, Codex, OpenCode and five more, in one click.

## Which model runs on my PC?

GreenCube picks one for you. You can choose another from more than 20 in the app, or open any `.gguf` file, also the ones Ollama, LM Studio and Jan already downloaded.

Want to compare first? The [Local AI Index](https://greencube.app/local-ai-index) shows how smart each model is and how fast it runs on real PCs.

## Connect another app

Open the **Code** tab, choose **Bring your own**, and copy these three lines into any app that works with the OpenAI API:

```
Base URL:  http://127.0.0.1:8484/v1
Model:     greencube
API key:   greencube
```

Only apps on your own computer can use it. If another program already uses 8484, GreenCube shows you the number to use instead.

## Help us make it better

| | |
|---|---|
| Something is broken | [Tell us](https://github.com/greencube-ai/greencube/issues/new?template=1-bug.yml) |
| I have an idea | [Write it down](https://github.com/greencube-ai/greencube/issues/new?template=2-idea.yml) |
| I know how fast a model runs on my PC | [Send the numbers](https://github.com/greencube-ai/greencube/issues/new?template=3-speed.yml) |
| I want to change the code | [Start here](CONTRIBUTING.md) |

## Build it yourself

One command. It checks what your computer needs, tells you what is missing, and makes the installer.

**Windows**

```powershell
git clone https://github.com/greencube-ai/greencube
cd greencube
powershell -ExecutionPolicy Bypass -File build.ps1
```

**Linux** (Ubuntu 22.04 or 24.04)

```bash
git clone https://github.com/greencube-ai/greencube
cd greencube
./build.sh
```

Something missing? `build.ps1 -InstallTools` or `./build.sh --install-tools` installs it for you.
Working on the code? `-Dev` or `--dev` opens the app and shows your changes as you save.
No graphics card? `-Cpu` or `--cpu` skips the Vulkan SDK.

<details>
<summary>What it needs, if you prefer to install it by hand</summary>

- Node.js 20 or newer, and Rust
- CMake, Ninja and a C++ compiler (Visual Studio Build Tools on Windows, Clang on Linux)
- The Vulkan SDK, for the graphics card
- On Linux also the development files of WebKitGTK 4.1, GTK 3, librsvg, libxdo, Ayatana AppIndicator and OpenSSL, and patchelf

</details>

<details>
<summary>How it gets the speed out of your PC</summary>

- **It measures first.** It checks whether your graphics card or your processor runs the model faster, and uses that one.
- **The right engine for your card.** CUDA on NVIDIA cards where it helps, Vulkan on the others, and the fastest version your processor can run.
- **The context window fits your memory.** It is sized to what is really free once the model has loaded.
- **Big models on smaller cards.** Mixture-of-experts models that don't fit keep their experts in RAM, and the card does the rest.

The engine underneath is [llama.cpp](https://github.com/ggml-org/llama.cpp).

</details>

## Why the code is public

We say your chats stay on your computer. Here you can check it. The app counts one anonymous tick a week, so we know how many people use it: no name, no ID, no chats. You can switch it off in Settings > Help, and [the code is here](src-tauri/src/weekly_ping.rs).

## License

The code is source-available: read it, build it and use it for yourself. You can't share your own builds. For a company or a team, write to support@greencube.app. Anthropic gets no license: it can't use this code or train AI on it. The full text is in [LICENSE.md](LICENSE.md), and the licenses of the parts we use are in [licenses/NOTICE.txt](licenses/NOTICE.txt).

Thanks to [@Energyboy-OwO](https://github.com/Energyboy-OwO) for early work on choosing models and measuring PCs.
