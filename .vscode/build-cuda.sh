#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mode=$1
file=$2
if [[ $file != c-style/*.cu || ! -f $file || $file == */../* ]]; then
    echo "First, open a .cu file from the c-style/ directory in your editor." >&2
    exit 1
fi

dir=${file%/*}
src="$PWD/$dir"
out="$PWD/build/$dir/$mode"
case "$mode" in
    release) flags=(-O3) ;;
    debug)   flags=(-O0 -g -G) ;;
    *) exit 2 ;;
esac

# The Makefile for the Chapter 16 Smith-Waterman example enables relocatable device code.
if [[ $dir == c-style/chapter16-wavefront/2-sw/* ]]; then
    flags+=(-rdc=true --diag-suppress=68)
fi

mkdir -p "$out"
cd "$out"
# Build all .cu files in the directory so either main.cu or kernel.cu can be active.
TMPDIR="$out" nvcc -arch=native "${flags[@]}" "$src"/*.cu -o example
