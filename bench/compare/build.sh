#!/bin/bash
# Builds the two comparison workers. Expects, under build/compare:
#   upstream/  llama.cpp source at de96f03cdc2114d6f00a2eae251e8ec800957907
#   cpu/       its CPU build: cmake -S upstream -B cpu -DCMAKE_BUILD_TYPE=Release
#              -DGGML_METAL=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
#   base.gguf  upstream/convert_hf_to_gguf.py models/Qwen3.5-0.8B --outtype bf16
#   pure.gguf  cpu/bin/llama-quantize --pure base.gguf pure.gguf Q4_0
#   q4.gguf    cpu/bin/llama-quantize base.gguf q4.gguf Q4_0
# Then: python bench/compare/run.py {bf16,pure,q4} > build/compare/<format>.jsonl
set -eu
dir=build/compare
src=$dir/upstream
lib=$PWD/$dir/cpu/bin
cmake --build --preset release --target bibbity_core
flags=(-O3 -DNDEBUG -std=c++20 -mcpu=apple-m5 -mno-outline bench/compare/cpu.cpp)
clang++ "${flags[@]}" -Isrc build/release/libbibbity_core.a -framework Accelerate -o "$dir/bib"
clang++ "${flags[@]}" -DUSE_LLAMA -I"$src/include" -I"$src/ggml/include" \
  -L"$lib" -Wl,-rpath,"$lib" -lllama -o "$dir/llama"
