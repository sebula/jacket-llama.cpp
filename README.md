# llama.cpp for Macs with an NVIDIA card

[llama.cpp](https://github.com/ggml-org/llama.cpp) for Apple silicon Macs that can use an NVIDIA eGPU, the Mac's own GPU, or both together. The card runs
through [Jacket](https://getjacket.app).

## Get it

Install Jacket, then download the [latest release](https://github.com/sebula/jacket-llama.cpp/releases/latest) and unpack it. There is a new one for
llama.cpp's newest build every day.

## Run a model

```bash
./bin/llama-server -m model.gguf
```

The model goes to the NVIDIA card. If it doesn't fit, the rest runs on the Mac's GPU, so you can use models bigger than the card's memory.

To choose yourself:

```bash
./bin/llama-server -m model.gguf -dev CUDA0                  # only the NVIDIA card
./bin/llama-server -m model.gguf -dev MTL0                   # only the Mac's GPU
./bin/llama-server -m model.gguf -dev CUDA0,MTL0 -ts 3,1     # three quarters on the card
```

Everything else works as in llama.cpp.

## Unsloth

Releases named `unsloth-…` are the same for [Unsloth's version of llama.cpp](https://github.com/unslothai/llama.cpp).

## Contributing

How the builds are made: [BUILDING.md](BUILDING.md).

## Licence

MIT, as llama.cpp and Unsloth's version of it. NVIDIA's libraries aren't in the downloads; they come from NVIDIA, on your Mac.
