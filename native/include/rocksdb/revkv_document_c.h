// Copyright (c) 2026 RevKV authors.
// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#if defined(_WIN32)
#if defined(REVKV_DOCUMENT_EXPORTS)
#define REVKV_NATIVE_API __declspec(dllexport)
#else
#define REVKV_NATIVE_API __declspec(dllimport)
#endif
#else
#define REVKV_NATIVE_API __attribute__((visibility("default")))
#endif

typedef struct RevKVNativeHandle RevKVNativeHandle;

typedef struct RevKVNativeBuffer {
  uint8_t* data;
  size_t len;
} RevKVNativeBuffer;

typedef enum RevKVNativeStatus {
  REVKV_NATIVE_OK = 0,
  REVKV_NATIVE_INVALID_ARGUMENT = 1,
  REVKV_NATIVE_CONFLICT = 2,
  REVKV_NATIVE_NOT_FOUND = 3,
  REVKV_NATIVE_CORRUPTION = 4,
  REVKV_NATIVE_IO_ERROR = 5,
  REVKV_NATIVE_BUSY = 6,
  REVKV_NATIVE_UNSUPPORTED = 7,
  REVKV_NATIVE_INTERNAL = 8
} RevKVNativeStatus;

// Every request is a length-delimited UTF-8 JSON object. Document/key bytes in
// JSON are base64 encoded. On success result contains canonical JSON. On error
// result contains {"code":...,"details":...,"message":...}. The caller owns
// every returned buffer and releases it with revkv_native_buffer_free().
REVKV_NATIVE_API int revkv_native_build_identity(RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_open(const uint8_t* request,
                                       size_t request_len,
                                       RevKVNativeHandle** handle,
                                       RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_close(RevKVNativeHandle* handle,
                                        RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_put(RevKVNativeHandle* handle,
                                      const uint8_t* request,
                                      size_t request_len,
                                      RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_patch(RevKVNativeHandle* handle,
                                        const uint8_t* request,
                                        size_t request_len,
                                        RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_patch_multi(RevKVNativeHandle* handle,
                                              const uint8_t* request,
                                              size_t request_len,
                                              RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_mutation_replay(
    RevKVNativeHandle* handle, const uint8_t* request, size_t request_len,
    RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_get_latest(RevKVNativeHandle* handle,
                                             const uint8_t* request,
                                             size_t request_len,
                                             RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_get_inference_view(
    RevKVNativeHandle* handle, const uint8_t* request, size_t request_len,
    RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_get_policy_metadata(
    RevKVNativeHandle* handle, const uint8_t* request, size_t request_len,
    RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_get_projection_bundle(
    RevKVNativeHandle* handle, const uint8_t* request, size_t request_len,
    RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_begin_inference(
    RevKVNativeHandle* handle, const uint8_t* request, size_t request_len,
    RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_end_inference(
    RevKVNativeHandle* handle, const uint8_t* request, size_t request_len,
    RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_rebase(RevKVNativeHandle* handle,
                                         const uint8_t* request,
                                         size_t request_len,
                                         RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_delete(RevKVNativeHandle* handle,
                                         const uint8_t* request,
                                         size_t request_len,
                                         RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_compact(RevKVNativeHandle* handle,
                                          const uint8_t* request,
                                          size_t request_len,
                                          RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_snapshot(RevKVNativeHandle* handle,
                                           const uint8_t* request,
                                           size_t request_len,
                                           RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_trace(RevKVNativeHandle* handle,
                                        const uint8_t* request,
                                        size_t request_len,
                                        RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_ledger_apply(RevKVNativeHandle* handle,
                                               const uint8_t* request,
                                               size_t request_len,
                                               RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_ledger_snapshot(RevKVNativeHandle* handle,
                                                  const uint8_t* request,
                                                  size_t request_len,
                                                  RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_ledger_get(RevKVNativeHandle* handle,
                                             const uint8_t* request,
                                             size_t request_len,
                                             RevKVNativeBuffer* result);
REVKV_NATIVE_API void revkv_native_buffer_free(RevKVNativeBuffer* buffer);
REVKV_NATIVE_API int revkv_native_ledger_owner_index(RevKVNativeHandle* handle,
    const uint8_t* request, size_t request_len, RevKVNativeBuffer* result);
REVKV_NATIVE_API int revkv_native_ledger_owner_related(RevKVNativeHandle* handle,
    const uint8_t* request, size_t request_len, RevKVNativeBuffer* result);

#ifdef __cplusplus
}  // extern "C"
#endif
