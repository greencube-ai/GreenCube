# Helping GreenCube

You don't have to write code to help.

- **Something is broken?** [Tell us](https://github.com/greencube-ai/greencube/issues/new?template=1-bug.yml). Two lines are enough.
- **You have an idea?** [Write it down](https://github.com/greencube-ai/greencube/issues/new?template=2-idea.yml).
- **You know how fast a model runs on your PC?** [Send the numbers](https://github.com/greencube-ai/greencube/issues/new?template=3-speed.yml). They help everybody with the same card.

## Changing the code

1. Fork this repository and make a branch.
2. Build it: `powershell -ExecutionPolicy Bypass -File build.ps1 -Dev` on Windows, `./build.sh --dev` on Linux.
3. Open a pull request and say what you changed and how you checked it.

Small pull requests are the easiest to accept. For something big, open an idea first, so you don't do the work twice.

Three rules:

- **Speed and memory changes need numbers.** Before and after, on a real PC.
- **Nothing leaves the PC without the person knowing.** Every network call has to be one the person can see or switch off. The app sends one anonymous count a week (week, first week, version, system), with a switch in Settings > Help. We won't accept more than that.
- **Your change can be part of the official app.** That is section 5 of the [license](LICENSE.md).

## Security or privacy problems

Please write to **support@greencube.app** first, so we can fix it before others read about it.
