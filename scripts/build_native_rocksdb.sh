#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
upstream_sha="410c5623195ecbe4699b9b5a5f622c7325cec6fe"
archive_sha="41d782ccb972a032425a5e5558dd44016efebac38bdeeb143a13a87d35e3a87d"
patch_sha="02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287"
patched_source_manifest_sha="0204444da9d6f447174b89133b6fef5911568b1ebe8aa2d39dda111acfd255f0"
patch_id="${patch_sha:0:12}"
archive_url="https://codeload.github.com/facebook/rocksdb/tar.gz/${upstream_sha}"
patchset_file="${repo_root}/native/rocksdb/PATCHSET"
patch_files=(
  "${repo_root}/native/rocksdb/patches/0001-revkv-integrate-document-rebase-into-compaction.patch"
  "${repo_root}/native/rocksdb/patches/0002-add-native-owner-ledger-and-atomic-outbox.patch"
  "${repo_root}/native/rocksdb/patches/0003-add-native-publication-crash-test-hook.patch"
  "${repo_root}/native/rocksdb/patches/0004-arm-natural-rebase-in-patch-operands.patch"
  "${repo_root}/native/rocksdb/patches/0005-fence-legacy-writers-with-format-column-family.patch"
  "${repo_root}/native/rocksdb/patches/0006-preserve-semantic-intent-during-manual-physical-compaction.patch"
  "${repo_root}/native/rocksdb/patches/0007-persist-mutation-idempotency-across-rebase-and-reopen.patch"
  "${repo_root}/native/rocksdb/patches/0008-add-single-pass-latest-block-projections.patch"
  "${repo_root}/native/rocksdb/patches/0009-add-test-only-matched-sst-semantic-toggle.patch"
  "${repo_root}/native/rocksdb/patches/0010-add-compound-revisions-and-folded-updates-v2.patch"
  "${repo_root}/native/rocksdb/patches/0011-add-verified-coalesced-folded-fallback.patch"
  "${repo_root}/native/rocksdb/patches/0012-bump-folded-latest-authoritative-renderer.patch"
  "${repo_root}/native/rocksdb/patches/0013-preserve-context-for-large-coalesced-folds.patch"
  "${repo_root}/native/rocksdb/patches/0014-derive-folded-updates-from-native-patch-intervals.patch"
  "${repo_root}/native/rocksdb/patches/0015-add-lightweight-policy-metadata-read.patch"
  "${repo_root}/native/rocksdb/patches/0016-arm-source-bound-plan-without-triggering-job.patch"
  "${repo_root}/native/rocksdb/patches/0017-reuse-validated-text-within-full-merge.patch"
  "${repo_root}/native/rocksdb/patches/0018-index-installed-publications-and-point-read-ledger.patch"
  "${repo_root}/native/rocksdb/patches/0019-index-exact-owner-artifacts.patch"
)
patch_hashes=(
  "22f7f404a611cf79dfbd237748e1fd74bdb2f2d895b3a3aaa2ed69cbccd60eb0"
  "cddbc2c713d1a9ae115d680212766a6ad03aef5bb32fc83f3c1108a9e9cd9060"
  "89cbabde355391533cdc920bae51fa502f77b42c7fe3a5ed0209fe709e055cc2"
  "d848c1d4f995b38f6292f87aa15b35c9818406ae74ed3721ca69b7d506759216"
  "fa6797ca03eae14e81681fcec41f2535782b9f05a724406b9415a84e8895497c"
  "eea0036ee3f3522fe08e8a434ad2b101e832f2a2d1ec867cd2bb2cd6f5f57712"
  "4fe65bebbb1ca8c169e5cb7ba32a93698032039e2d7244e4cdf0bd15f4014bcb"
  "9f9d3c1978b4a1ca50d373cfcdca9f833c09c9ee5f528041dc4021192765cfb5"
  "12c06c154043e47423f29263c48fd736a6d29d7478358cb411acc9545fa9c987"
  "8e1c9d761f705e65f886527cf2242889cf6541053e0c8177e5f6a3a72a58ea6e"
  "a048990e425e2be4ebb34706a2e0c4d4ccb60d1958a7ff5678633c4d98886418"
  "e4300659e347d71e7d5be16b6760101edb80ab309b9337c84281a653d76840a1"
  "61eaa47934081801b78b62fd6aa2258e4bcc4f1162faf7ccb9ed4c5cd8cda1ce"
  "6e7f41328de3f81c0c3532b16967af3dd982aa5ea756cfbb9b70de6408f7d0b2"
  "652d1fd9f4b338a9e20f4d29c608e83368baffc6dde1511c37acdb3d9f4a919d"
  "4ecbaeb8cdf2de12c77e562dc0f0fb9b97fef2961c6af4dda970a17cf772f2f6"
  "27fa93f9e98a8475f4a2654302487f9f5d179c4ec0f73b5b073de8f3c4b6d2fb"
  "61c1185c52ebd5969549834d592b6727ab862cf9a85956b0792975bbb1e374aa"
  "040c2bcb4c9d004595221faf7f808ced5fd1e75a03e1f6c1a9453514cc0c298d"
)

state_root="${REVKV_NATIVE_STATE_ROOT:-${repo_root}/.native}"
archive="${REVKV_ROCKSDB_ARCHIVE:-${repo_root}/.deps/rocksdb-410c5623.tar.gz}"
source_root="${REVKV_ROCKSDB_SOURCE:-${state_root}/rocksdb-src-${upstream_sha}-${patch_id}}"
build_root="${REVKV_ROCKSDB_BUILD:-${state_root}/rocksdb-build-${upstream_sha}-${patch_id}}"
jobs="${REVKV_BUILD_JOBS:-8}"

mkdir -p "${state_root}" "${state_root}/ccache" "${state_root}/tmp"
if [[ ! -f "${archive}" ]]; then
  mkdir -p "$(dirname "${archive}")"
  curl -fsSL "${archive_url}" -o "${archive}"
fi
printf '%s  %s\n' "${archive_sha}" "${archive}" | sha256sum --check --status
printf '%s  %s\n' "${patch_sha}" "${patchset_file}" | sha256sum --check --status
for index in "${!patch_files[@]}"; do
  printf '%s  %s\n' "${patch_hashes[$index]}" "${patch_files[$index]}" \
    | sha256sum --check --status
done

marker="${source_root}/.revkv-native-patch-sha256"
if [[ ! -d "${source_root}" ]]; then
  mkdir -p "${source_root}"
  tar -xzf "${archive}" --strip-components=1 -C "${source_root}"
  for patch_file in "${patch_files[@]}"; do
    patch --batch --dry-run -d "${source_root}" -p1 <"${patch_file}"
    patch --batch --no-backup-if-mismatch -d "${source_root}" -p1 <"${patch_file}"
  done
  printf '%s\n' "${patch_sha}" >"${marker}"
elif [[ ! -f "${marker}" ]] || [[ "$(<"${marker}")" != "${patch_sha}" ]]; then
  printf 'refusing unqualified existing source tree: %s\n' "${source_root}" >&2
  exit 2
fi
if [[ ! -f "${source_root}/include/rocksdb/revkv_document_c.h" ]]; then
  printf 'qualified marker exists but native source is missing: %s\n' "${source_root}" >&2
  exit 2
fi
actual_source_manifest_sha="$({
  cd "${source_root}"
  find . -type f ! -name '.revkv-native-patch-sha256' -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 sha256sum
} | sha256sum | awk '{print $1}')"
if [[ "${actual_source_manifest_sha}" != "${patched_source_manifest_sha}" ]]; then
  printf 'refusing modified native source tree: %s\n' "${source_root}" >&2
  printf 'expected manifest %s, observed %s\n' \
    "${patched_source_manifest_sha}" "${actual_source_manifest_sha}" >&2
  exit 2
fi

for readable in revkv_document.cc revkv_document_c.h revkv_compaction.h; do
  case "${readable}" in
    revkv_document.cc)
      checked_source="${source_root}/utilities/revkv_document/${readable}"
      checked_copy="${repo_root}/native/${readable}" ;;
    *)
      checked_source="${source_root}/include/rocksdb/${readable}"
      checked_copy="${repo_root}/native/include/rocksdb/${readable}" ;;
  esac
  if ! cmp --silent "${checked_source}" "${checked_copy}"; then
    printf 'readable Native source differs from verified patched source: %s\n' "${readable}" >&2
    exit 2
  fi
done
printf 'PASS: readable Native C++ and headers match the verified patched source\n'

cmake -S "${source_root}" -B "${build_root}" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DROCKSDB_BUILD_SHARED=ON \
  -DWITH_REVKV_DOCUMENT=ON \
  -DREVKV_NATIVE_PATCH_SHA256="${patch_sha}" \
  -DWITH_TESTS=OFF \
  -DWITH_BENCHMARK_TOOLS=OFF \
  -DWITH_CORE_TOOLS=OFF \
  -DWITH_TOOLS=OFF \
  -DWITH_GFLAGS=OFF \
  -DWITH_SNAPPY=OFF \
  -DWITH_LZ4=OFF \
  -DWITH_ZLIB=ON \
  -DWITH_ZSTD=OFF \
  -DWITH_BZ2=OFF \
  -DWITH_LIBURING=OFF \
  -DWITH_JEMALLOC=OFF \
  -DUSE_RTTI=ON

CCACHE_DIR="${state_root}/ccache" \
CCACHE_TEMPDIR="${state_root}/tmp" \
TMPDIR="${state_root}/tmp" \
  cmake --build "${build_root}" --target revkv_document -j "${jobs}"

library="${build_root}/librevkv_document.so"
test -f "${library}"
printf 'REVKV_NATIVE_LIBRARY=%s\n' "${library}"
printf 'REVKV_NATIVE_EXPECTED_PATCH_SHA256=%s\n' "${patch_sha}"
sha256sum "${library}" "${build_root}/librocksdb.so.10.4.2"
