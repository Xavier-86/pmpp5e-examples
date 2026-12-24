#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mode=$1
file=$2
if [[ $file != c-style/*.cu || ! -f $file || $file == */../* ]]; then
    echo "请先在编辑器中打开 c-style 下要运行的 .cu 文件。" >&2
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

# 第 16 章 Smith-Waterman 示例的 Makefile 启用了可重定位设备代码。
if [[ $dir == c-style/chapter16-wavefront/2-sw/* ]]; then
    flags+=(-rdc=true --diag-suppress=68)
fi

mkdir -p "$out"
cd "$out"
# 同一目录下的 .cu 属于同一个程序，打开 main.cu 或 kernel.cu 都能构建。
TMPDIR="$out" nvcc -arch=native "${flags[@]}" "$src"/*.cu -o example
