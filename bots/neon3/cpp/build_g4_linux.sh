#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cxx=${CXX:-g++}
version=$("$cxx" -dumpfullversion)
if [[ $(uname -sm) != 'Linux x86_64' || ! $version =~ ^[0-9]+(\.[0-9]+)*$ || ${version%%.*} -lt 12 ]]; then
    printf 'Expected x86_64 Linux and GCC 12 or newer, found %s (%s)\n' "$version" "$(uname -sm)" >&2
    exit 2
fi
build=${1:-../build}
mkdir -p -- "$build"
flags=(-std=c++20 -O3 -mavx2 -mfma -mbmi2 -fno-fast-math -ffp-contract=off
       -DNDEBUG -pthread -fPIC -fvisibility=hidden -Iinclude)
nn="$build/g4_nn_kernels.o"
api="$build/g4_vec_env_lib.o"
"$cxx" "${flags[@]}" -c src/g4_nn_kernels.cpp -o "$nn"
"$cxx" "${flags[@]}" -c src/g4_vec_env_lib.cpp -o "$api"
"$cxx" "${flags[@]}" -shared "$api" "$nn" -o "$build/libtt_vec_env_v4.so"
"$cxx" "${flags[@]}" src/g4_m0_tests.cpp "$api" "$nn" -o "$build/g4_m0_tests"
while read -r target source; do
    "$cxx" "${flags[@]}" "src/$source.cpp" "$nn" -o "$build/$target"
done <<'TARGETS'
serve-v4-g4 serve_v4_g4
gen-g4-valcal-data g4_gen_valcal_data
gen-g4-qhead-data g4_gen_qhead_data
g4_m2h_tests g4_m2h_tests
TARGETS
printf 'Built Gen 4 shared library and executables with GCC %s\n' "$version"

