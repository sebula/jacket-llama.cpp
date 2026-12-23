# llama.cpp for Macs with an NVIDIA card

[llama.cpp](https://github.com/ggml-org/llama.cpp)'s own source, unchanged, built for Apple silicon Macs with both
GPUs in one set of programs: Metal (the Mac's own GPU) and CUDA (an NVIDIA card, which runs through
[Jacket](https://getjacket.app)). Each backend is a library of its own, picked when a program starts, so the same
programs run with either GPU or both:

```text
llama-server -m model.gguf -ngl 99 -dev CUDA0            # the card only
llama-server -m model.gguf -ngl 99 -dev MTL0             # the Mac's GPU only
llama-server -m model.gguf -ngl 99 -dev CUDA0,MTL0 -ts 44,4   # split by layers between them
```

Downloads: the [Releases](https://github.com/sebula/jacket-llama.cpp/releases), one per llama.cpp tag
(`llama.cpp-<tag>-macos-arm64.tar.gz`: the `bin` folder of the build). Built on GitHub's runners by
`.github/workflows/build.yml` (`build.sh`). llama.cpp's newest build is built daily; the builds that apps name, such
as Bionic's (LM Studio), are added to `tags.txt` by hand, and their releases stay up when newer ones come.

For scripts, GitHub's [latest release](https://github.com/sebula/jacket-llama.cpp/releases/latest) is always llama.cpp's
newest build here:

```sh
repo=https://github.com/sebula/jacket-llama.cpp/releases
tag=$(basename "$(curl -fsSLI -o /dev/null -w '%{url_effective}' $repo/latest)")
curl -fL "$repo/download/$tag/llama.cpp-$tag-macos-arm64.tar.gz" | tar xz   # bin/llama-server and the others
```

Apps that run their own fork of llama.cpp get a build of that fork's source too, unchanged, released as
`<fork>-<its tag>`: `unsloth-…` for [Unsloth](https://github.com/unslothai/llama.cpp)'s (MIT), from the source
archive each of its releases publishes, checked against that release's sha256; its latest is built daily.

Nothing of NVIDIA's is in these archives: the CUDA libraries the programs use come from NVIDIA, on your Mac.

Licence: the build scripts are MIT; llama.cpp and Unsloth's fork of it are MIT (their own licence, in their source).
