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
`.github/workflows/build.yml` (`build.sh`); `tags.txt` lists the tags built.

Nothing of NVIDIA's is in these archives: the CUDA libraries the programs use come from NVIDIA, on your Mac.

Licence: the build scripts are MIT; llama.cpp is MIT (its own licence, in its source).
