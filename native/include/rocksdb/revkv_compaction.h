// Copyright (c) 2026 RevKV authors.
// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rocksdb/merge_operator.h"

namespace ROCKSDB_NAMESPACE {

// A job-scoped authorization token created before a compaction reads input.
// The document implementation uses it to hold its exclusive representation
// gate through VersionSet::LogAndApply. Generic MergeOperators never receive
// one and therefore retain byte-for-byte upstream behavior.
class RevKVCompactionContext {
 public:
  virtual ~RevKVCompactionContext() = default;
  virtual bool eligible() const = 0;
  virtual const char* keep_reason() const = 0;
};

struct RevKVCompactionRequest {
  uint64_t job_id = 0;
  std::string column_family_name;
  int input_level = 0;
  int output_level = 0;
  int reason = 0;
  bool manual = false;
  bool no_snapshots = false;
  uint64_t input_files = 0;
  uint64_t input_bytes = 0;
  uint64_t input_smallest_seqno = 0;
  uint64_t input_largest_seqno = 0;
  std::vector<uint64_t> input_file_numbers;
  std::string smallest_user_key;
  std::string largest_user_key;
};

// Optional extension reached from MergeHelper, never from EventListener. A
// successful call writes the returned representation directly into the SST
// currently being built. Finish() is called only after the corresponding
// VersionEdit succeeds or definitively fails.
class RevKVCompactionExtension {
 public:
  virtual ~RevKVCompactionExtension() = default;

  virtual std::shared_ptr<RevKVCompactionContext> Begin(
      const RevKVCompactionRequest& request) const = 0;

  virtual bool FullMergeForCompaction(
      const RevKVCompactionContext& context,
      const MergeOperator::MergeOperationInputV3& merge_in,
      MergeOperator::MergeOperationOutputV3* merge_out) const = 0;

  virtual void Keep(const RevKVCompactionContext& context, const Slice& key,
                    const char* reason) const = 0;

  virtual void Finish(const RevKVCompactionContext& context, bool installed,
                      uint64_t output_files,
                      uint64_t output_bytes,
                      const std::vector<uint64_t>& output_file_numbers) const = 0;
};

}  // namespace ROCKSDB_NAMESPACE
