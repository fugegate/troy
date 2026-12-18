#!/bin/sh
# Archiver for C code that dependencies build for x86_64-pc-windows-gnullvm
# (`.cargo/config.toml` names it): the llvm-ar next to gnullvm-cc.sh's clang.
exec "${LLVM_PREFIX:-/opt/homebrew/opt/llvm}/bin/llvm-ar" "$@"
