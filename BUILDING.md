# How the builds are made

- `.github/workflows/build.yml` runs `build.sh` on GitHub's runners. llama.cpp's newest build is built daily; other tags can be added to `tags.txt`.
- **The one change to llama.cpp** ([`card_first/`](card_first)): without `-ts`, a model goes to the NVIDIA card first and only what doesn't fit goes to
  the Mac's GPU. llama.cpp itself shares the layers by free memory. `-ts`, `-dev`, the context size and `--fit-target` work as in llama.cpp.
- **Unsloth's fork** is built the same way, from the source archive of each of its releases, checked against that release's sha256. Released as `unsloth-<tag>`.
- Older releases may be removed.

The newest llama.cpp build, for scripts:

```sh
repo=https://github.com/sebula/jacket-llama.cpp/releases
tag=$(basename "$(curl -fsSLI -o /dev/null -w '%{url_effective}' $repo/latest)")
curl -fL "$repo/download/$tag/llama.cpp-$tag-macos-arm64.tar.gz" | tar xz   # bin/llama-server and the others
```
