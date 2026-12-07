// Copyright (c) 2026 RevKV authors.
// SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only

#include "rocksdb/revkv_document_c.h"

#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "rocksdb/db.h"
#include "rocksdb/merge_operator.h"
#include "rocksdb/options.h"
#include "rocksdb/revkv_compaction.h"
#include "rocksdb/slice.h"
#include "rocksdb/write_batch.h"
#include "rocksdb/utilities/options_util.h"

#ifndef REVKV_NATIVE_PATCH_SHA256
#define REVKV_NATIVE_PATCH_SHA256 \
  "0000000000000000000000000000000000000000000000000000000000000000"
#endif

namespace ROCKSDB_NAMESPACE {
namespace revkv {
namespace {

constexpr char kDocumentColumnFamily[] = "revkv_documents_v1";
constexpr char kOwnerColumnFamily[] = "revkv_owner_ledger_v2";
constexpr char kFormatGuardColumnFamily[] = "revkv_format_guard_v3";
constexpr char kFormatGuardKey[] = "\0REVKV_FORMAT_GUARD";
constexpr char kFormatGuardMagic[] = "RVKVFMT1";
constexpr char kOwnerSequenceKey[] = "M:sequence";
constexpr char kOwnerRecordPrefix[] = "R:";
constexpr char kOutboxRecordPrefix[] = "O:";
constexpr char kMutationReplayPrefix[] = "I:";
constexpr char kPutMutationReplayPrefix[] = "P:";
constexpr char kLegacyPutQuarantinePrefix[] = "Q:";
constexpr char kLegacyPutQuarantineMagic[] = "RVKVLPQ1";
constexpr char kMutationReplayMagic[] = "RVKVIDM1";
constexpr char kStateMagic[] = "RVKVDOC1";
constexpr char kOperandMagic[] = "RVKVPAT1";
constexpr char kCompoundHunksMagic[] = "RKVHMV2\0";
constexpr uint16_t kCompoundHunksVersion = 1;
constexpr uint16_t kRepresentationVersion = 3;
constexpr uint16_t kPatchOperandVersion = 4;
constexpr uint16_t kFormatGuardSchemaVersion = 1;
constexpr uint16_t kWriterVersion = 5;
constexpr uint16_t kMutationReplayVersion = 1;
constexpr uint64_t kMaxDocumentBytes = 256ULL * 1024 * 1024;
constexpr uint64_t kMaxLedgerRecordBytes = 32ULL * 1024 * 1024;
constexpr uint32_t kMaxPatchCount = 1000000;
constexpr uint32_t kMaxCompoundHunks = 256;
constexpr size_t kMaxTraceEvents = 4096;
constexpr size_t kMaxPendingPublications = 256;
constexpr size_t kMaxLedgerGetKeys = 256;

struct NativeResult {
  int status = REVKV_NATIVE_OK;
  std::string json;
};

std::string JsonEscape(const std::string& value) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(value.size() + 2);
  out.push_back('"');
  for (unsigned char c : value) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0xf]);
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return out;
}

NativeResult Error(int status, const char* code, const std::string& message,
                   const std::string& details = "{}") {
  NativeResult result;
  result.status = status;
  result.json = "{\"code\":" + JsonEscape(code) + ",\"details\":" +
                details + ",\"message\":" + JsonEscape(message) + "}";
  return result;
}

NativeResult Ok(std::string json) {
  return NativeResult{REVKV_NATIVE_OK, std::move(json)};
}

struct JsonValue {
  enum class Type { kString, kStringList, kUint, kBool, kNull, kRaw };
  Type type = Type::kNull;
  std::string string_value;
  std::vector<std::string> string_list;
  uint64_t uint_value = 0;
  bool bool_value = false;
};

class JsonObject {
 public:
  // Ledger records contain nested diagnostic payloads. Keep the public request
  // grammar unchanged; only this bounded reader accepts those payloads.
  static NativeResult ParseRecord(const std::string& input, JsonObject* out) {
    Parser parser(input.data(), input.size(), true);
    std::string error;
    if (!parser.ParseObject(&out->values_, &error)) {
      return Error(REVKV_NATIVE_CORRUPTION, "OWNER_INDEX_RECORD_INVALID", error);
    }
    return Ok("{}");
  }

  NativeResult RequireObject(const std::string& key, JsonObject* out) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type != JsonValue::Type::kRaw ||
        it->second.string_value.empty() || it->second.string_value[0] != '{') {
      return Error(REVKV_NATIVE_CORRUPTION, "OWNER_INDEX_OBJECT_INVALID", key);
    }
    return ParseRecord(it->second.string_value, out);
  }

  static NativeResult Parse(const uint8_t* data, size_t len, JsonObject* out) {
    if (out == nullptr || (data == nullptr && len != 0)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_JSON",
                   "null JSON input");
    }
    Parser parser(reinterpret_cast<const char*>(data), len);
    std::string error;
    if (!parser.ParseObject(&out->values_, &error)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_JSON", error);
    }
    return Ok("{}");
  }

  bool Has(const std::string& key) const {
    return values_.find(key) != values_.end();
  }

  NativeResult RequireString(const std::string& key, std::string* value) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type != JsonValue::Type::kString) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "MISSING_FIELD",
                   "required string field is missing",
                   "{\"field\":" + JsonEscape(key) + "}");
    }
    *value = it->second.string_value;
    return Ok("{}");
  }

  NativeResult RequireStringList(
      const std::string& key, const std::vector<std::string>** value) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type != JsonValue::Type::kStringList) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "MISSING_FIELD",
                   "required string list field is missing",
                   "{\"field\":" + JsonEscape(key) + "}");
    }
    *value = &it->second.string_list;
    return Ok("{}");
  }

  NativeResult OptionalString(const std::string& key,
                              std::optional<std::string>* value) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type == JsonValue::Type::kNull) {
      value->reset();
      return Ok("{}");
    }
    if (it->second.type != JsonValue::Type::kString) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_FIELD",
                   "optional field must be a string",
                   "{\"field\":" + JsonEscape(key) + "}");
    }
    *value = it->second.string_value;
    return Ok("{}");
  }

  NativeResult RequireUint(const std::string& key, uint64_t* value) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type != JsonValue::Type::kUint) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "MISSING_FIELD",
                   "required unsigned integer field is missing",
                   "{\"field\":" + JsonEscape(key) + "}");
    }
    *value = it->second.uint_value;
    return Ok("{}");
  }

  NativeResult OptionalUint(const std::string& key,
                            std::optional<uint64_t>* value) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type == JsonValue::Type::kNull) {
      value->reset();
      return Ok("{}");
    }
    if (it->second.type != JsonValue::Type::kUint) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_FIELD",
                   "optional field must be an unsigned integer",
                   "{\"field\":" + JsonEscape(key) + "}");
    }
    *value = it->second.uint_value;
    return Ok("{}");
  }

  NativeResult OptionalBool(const std::string& key, bool default_value,
                            bool* value) const {
    auto it = values_.find(key);
    if (it == values_.end() || it->second.type == JsonValue::Type::kNull) {
      *value = default_value;
      return Ok("{}");
    }
    if (it->second.type != JsonValue::Type::kBool) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_FIELD",
                   "optional field must be a boolean",
                   "{\"field\":" + JsonEscape(key) + "}");
    }
    *value = it->second.bool_value;
    return Ok("{}");
  }

 private:
  class Parser {
   public:
    Parser(const char* data, size_t len, bool record_mode = false)
        : data_(data), len_(len), record_mode_(record_mode) {}

    bool ParseObject(std::map<std::string, JsonValue>* values,
                     std::string* error) {
      SkipWhitespace();
      if (!Consume('{')) {
        *error = "JSON request must be an object";
        return false;
      }
      SkipWhitespace();
      if (Consume('}')) {
        SkipWhitespace();
        return End(error);
      }
      while (true) {
        std::string key;
        if (!ParseString(&key, error)) {
          return false;
        }
        if (values->find(key) != values->end()) {
          *error = "duplicate JSON object key";
          return false;
        }
        SkipWhitespace();
        if (!Consume(':')) {
          *error = "expected ':' after JSON object key";
          return false;
        }
        SkipWhitespace();
        JsonValue value;
        if (!ParseValue(&value, error)) {
          return false;
        }
        values->emplace(std::move(key), std::move(value));
        SkipWhitespace();
        if (Consume('}')) {
          SkipWhitespace();
          return End(error);
        }
        if (!Consume(',')) {
          *error = "expected ',' or '}' in JSON object";
          return false;
        }
        SkipWhitespace();
      }
    }

   private:
    void SkipWhitespace() {
      while (pos_ < len_ && std::isspace(
                                 static_cast<unsigned char>(data_[pos_]))) {
        ++pos_;
      }
    }

    bool Consume(char expected) {
      if (pos_ < len_ && data_[pos_] == expected) {
        ++pos_;
        return true;
      }
      return false;
    }

    bool End(std::string* error) const {
      if (pos_ != len_) {
        *error = "trailing bytes after JSON request";
        return false;
      }
      return true;
    }

    static void AppendUtf8(uint32_t cp, std::string* out) {
      if (cp <= 0x7f) {
        out->push_back(static_cast<char>(cp));
      } else if (cp <= 0x7ff) {
        out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
      } else {
        out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
      }
    }

    bool ParseString(std::string* value, std::string* error) {
      if (!Consume('"')) {
        *error = "expected JSON string";
        return false;
      }
      while (pos_ < len_) {
        unsigned char c = static_cast<unsigned char>(data_[pos_++]);
        if (c == '"') {
          return true;
        }
        if (c < 0x20) {
          *error = "control character in JSON string";
          return false;
        }
        if (c != '\\') {
          value->push_back(static_cast<char>(c));
          continue;
        }
        if (pos_ == len_) {
          *error = "truncated JSON escape";
          return false;
        }
        char escaped = data_[pos_++];
        switch (escaped) {
          case '"':
          case '\\':
          case '/':
            value->push_back(escaped);
            break;
          case 'b':
            value->push_back('\b');
            break;
          case 'f':
            value->push_back('\f');
            break;
          case 'n':
            value->push_back('\n');
            break;
          case 'r':
            value->push_back('\r');
            break;
          case 't':
            value->push_back('\t');
            break;
          case 'u': {
            if (len_ - pos_ < 4) {
              *error = "truncated JSON unicode escape";
              return false;
            }
            uint32_t cp = 0;
            for (int i = 0; i < 4; ++i) {
              char h = data_[pos_++];
              cp <<= 4;
              if (h >= '0' && h <= '9') {
                cp |= static_cast<uint32_t>(h - '0');
              } else if (h >= 'a' && h <= 'f') {
                cp |= static_cast<uint32_t>(h - 'a' + 10);
              } else if (h >= 'A' && h <= 'F') {
                cp |= static_cast<uint32_t>(h - 'A' + 10);
              } else {
                *error = "invalid JSON unicode escape";
                return false;
              }
            }
            if (cp >= 0xd800 && cp <= 0xdfff) {
              *error = "JSON surrogate escapes are not supported";
              return false;
            }
            AppendUtf8(cp, value);
            break;
          }
          default:
            *error = "invalid JSON escape";
            return false;
        }
      }
      *error = "unterminated JSON string";
      return false;
    }

    bool ParseValue(JsonValue* value, std::string* error) {
      if (pos_ == len_) {
        *error = "missing JSON value";
        return false;
      }
      if (data_[pos_] == '"') {
        value->type = JsonValue::Type::kString;
        return ParseString(&value->string_value, error);
      }
      if (record_mode_ && (data_[pos_] == '{' || data_[pos_] == '[' ||
                           data_[pos_] == '-')) {
        const size_t start = pos_;
        if (!SkipRecordValue(0, error)) return false;
        value->type = JsonValue::Type::kRaw;
        value->string_value.assign(data_ + start, pos_ - start);
        return true;
      }
      if (Consume('[')) {
        value->type = JsonValue::Type::kStringList;
        SkipWhitespace();
        if (Consume(']')) return true;
        do {
          SkipWhitespace();
          if (value->string_list.size() == kMaxLedgerGetKeys) {
            *error = "string list exceeds maximum size";
            return false;
          }
          std::string item;
          if (!ParseString(&item, error)) return false;
          value->string_list.push_back(std::move(item));
          SkipWhitespace();
          if (Consume(']')) return true;
        } while (Consume(','));
        *error = "expected ',' or ']' in string list";
        return false;
      }
      if (Match("true")) {
        value->type = JsonValue::Type::kBool;
        value->bool_value = true;
        return true;
      }
      if (Match("false")) {
        value->type = JsonValue::Type::kBool;
        value->bool_value = false;
        return true;
      }
      if (Match("null")) {
        value->type = JsonValue::Type::kNull;
        return true;
      }
      if (data_[pos_] < '0' || data_[pos_] > '9') {
        *error = "unsupported JSON value";
        return false;
      }
      const size_t number_start = pos_;
      uint64_t number = 0;
      while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') {
        uint64_t digit = static_cast<uint64_t>(data_[pos_] - '0');
        if (number > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
          if (record_mode_) {
            pos_ = number_start;
            value->type = JsonValue::Type::kRaw;
            return SkipRecordValue(0, error);
          }
          *error = "JSON integer overflow";
          return false;
        }
        number = number * 10 + digit;
        ++pos_;
      }
      if (record_mode_ && pos_ < len_ &&
          (data_[pos_] == '.' || data_[pos_] == 'e' || data_[pos_] == 'E')) {
        pos_ = number_start;
        value->type = JsonValue::Type::kRaw;
        return SkipRecordValue(0, error);
      }
      if (record_mode_ && pos_ - number_start > 1 && data_[number_start] == '0') {
        *error = "leading zero in ledger JSON number";
        return false;
      }
      value->type = JsonValue::Type::kUint;
      value->uint_value = number;
      return true;
    }

    bool Match(const char* literal) {
      size_t n = std::strlen(literal);
      if (len_ - pos_ < n ||
          std::memcmp(data_ + pos_, literal, n) != 0) {
        return false;
      }
      pos_ += n;
      return true;
    }

    bool SkipRecordValue(unsigned depth, std::string* error) {
      SkipWhitespace();
      if (depth > 64 || pos_ == len_) {
        *error = "ledger JSON nesting/truncation limit";
        return false;
      }
      if (data_[pos_] == '"') {
        std::string ignored;
        return ParseString(&ignored, error);
      }
      const bool object = data_[pos_] == '{';
      if (object || data_[pos_] == '[') {
        ++pos_;
        const char end = object ? '}' : ']';
        std::set<std::string> keys;
        SkipWhitespace();
        if (Consume(end)) return true;
        do {
          SkipWhitespace();
          if (object) {
            std::string key;
            if (!ParseString(&key, error)) return false;
            if (!keys.insert(key).second) {
              *error = "duplicate ledger JSON key";
              return false;
            }
            SkipWhitespace();
            if (!Consume(':')) { *error = "missing ledger JSON colon"; return false; }
          }
          if (!SkipRecordValue(depth + 1, error)) return false;
          SkipWhitespace();
          if (Consume(end)) return true;
        } while (Consume(','));
        *error = "invalid ledger JSON container";
        return false;
      }
      if (Match("null") || Match("true") || Match("false")) return true;
      Consume('-');
      const size_t start = pos_;
      while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
      if (pos_ == start || (pos_ - start > 1 && data_[start] == '0')) {
        *error = "invalid ledger JSON number";
        return false;
      }
      if (Consume('.')) {
        const size_t fraction = pos_;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        if (pos_ == fraction) { *error = "invalid JSON fraction"; return false; }
      }
      if (Consume('e') || Consume('E')) {
        if (!Consume('+')) Consume('-');
        const size_t exponent = pos_;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        if (pos_ == exponent) { *error = "invalid JSON exponent"; return false; }
      }
      return true;
    }

    const char* data_;
    size_t len_;
    bool record_mode_;
    size_t pos_ = 0;
  };

  std::map<std::string, JsonValue> values_;
};

constexpr char kBase64Alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string Base64Encode(const std::string& input) {
  std::string out;
  out.reserve(((input.size() + 2) / 3) * 4);
  size_t i = 0;
  while (i + 3 <= input.size()) {
    uint32_t n = (static_cast<uint8_t>(input[i]) << 16) |
                 (static_cast<uint8_t>(input[i + 1]) << 8) |
                 static_cast<uint8_t>(input[i + 2]);
    out.push_back(kBase64Alphabet[(n >> 18) & 63]);
    out.push_back(kBase64Alphabet[(n >> 12) & 63]);
    out.push_back(kBase64Alphabet[(n >> 6) & 63]);
    out.push_back(kBase64Alphabet[n & 63]);
    i += 3;
  }
  size_t remaining = input.size() - i;
  if (remaining != 0) {
    uint32_t n = static_cast<uint8_t>(input[i]) << 16;
    if (remaining == 2) {
      n |= static_cast<uint8_t>(input[i + 1]) << 8;
    }
    out.push_back(kBase64Alphabet[(n >> 18) & 63]);
    out.push_back(kBase64Alphabet[(n >> 12) & 63]);
    out.push_back(remaining == 2 ? kBase64Alphabet[(n >> 6) & 63] : '=');
    out.push_back('=');
  }
  return out;
}

int Base64Value(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

NativeResult Base64Decode(const std::string& input, std::string* output) {
  output->clear();
  if (input.size() % 4 != 0) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_BASE64",
                 "base64 length must be divisible by four");
  }
  output->reserve((input.size() / 4) * 3);
  for (size_t i = 0; i < input.size(); i += 4) {
    int a = Base64Value(static_cast<unsigned char>(input[i]));
    int b = Base64Value(static_cast<unsigned char>(input[i + 1]));
    bool pad2 = input[i + 2] == '=';
    bool pad3 = input[i + 3] == '=';
    int c = pad2 ? 0 : Base64Value(static_cast<unsigned char>(input[i + 2]));
    int d = pad3 ? 0 : Base64Value(static_cast<unsigned char>(input[i + 3]));
    if (a < 0 || b < 0 || c < 0 || d < 0 || (pad2 && !pad3) ||
        ((pad2 || pad3) && i + 4 != input.size())) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_BASE64",
                   "invalid base64 alphabet or padding");
    }
    uint32_t n = (static_cast<uint32_t>(a) << 18) |
                 (static_cast<uint32_t>(b) << 12) |
                 (static_cast<uint32_t>(c) << 6) |
                 static_cast<uint32_t>(d);
    output->push_back(static_cast<char>((n >> 16) & 0xff));
    if (!pad2) output->push_back(static_cast<char>((n >> 8) & 0xff));
    if (!pad3) output->push_back(static_cast<char>(n & 0xff));
  }
  if (output->size() > kMaxDocumentBytes) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "DOCUMENT_TOO_LARGE",
                 "decoded document exceeds the native size limit");
  }
  return Ok("{}");
}

using Hash = std::array<uint8_t, SHA256_DIGEST_LENGTH>;

Hash Sha256(const std::string& bytes) {
  Hash hash{};
  SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(),
         hash.data());
  return hash;
}

std::string HashHex(const Hash& hash) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.resize(hash.size() * 2);
  for (size_t i = 0; i < hash.size(); ++i) {
    out[2 * i] = kHex[hash[i] >> 4];
    out[2 * i + 1] = kHex[hash[i] & 0xf];
  }
  return out;
}

bool ParseHashHex(const std::string& hex, Hash* hash) {
  if (hex.size() != hash->size() * 2) return false;
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  for (size_t i = 0; i < hash->size(); ++i) {
    int hi = nibble(hex[2 * i]);
    int lo = nibble(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    (*hash)[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

bool IsValidUtf8(const std::string& value) {
  size_t i = 0;
  while (i < value.size()) {
    uint8_t c = static_cast<uint8_t>(value[i]);
    size_t width = 0;
    uint32_t cp = 0;
    if (c <= 0x7f) {
      width = 1;
      cp = c;
    } else if ((c & 0xe0) == 0xc0) {
      width = 2;
      cp = c & 0x1f;
    } else if ((c & 0xf0) == 0xe0) {
      width = 3;
      cp = c & 0x0f;
    } else if ((c & 0xf8) == 0xf0) {
      width = 4;
      cp = c & 0x07;
    } else {
      return false;
    }
    if (i + width > value.size()) return false;
    for (size_t j = 1; j < width; ++j) {
      uint8_t continuation = static_cast<uint8_t>(value[i + j]);
      if ((continuation & 0xc0) != 0x80) return false;
      cp = (cp << 6) | (continuation & 0x3f);
    }
    if ((width == 2 && cp < 0x80) || (width == 3 && cp < 0x800) ||
        (width == 4 && cp < 0x10000) || cp > 0x10ffff ||
        (cp >= 0xd800 && cp <= 0xdfff)) {
      return false;
    }
    i += width;
  }
  return true;
}

bool IsUtf8Boundary(const std::string& value, uint64_t offset) {
  if (offset > value.size()) return false;
  if (offset == 0 || offset == value.size()) return true;
  return (static_cast<uint8_t>(value[static_cast<size_t>(offset)]) & 0xc0) !=
         0x80;
}

void PutU16(uint16_t value, std::string* out) {
  out->push_back(static_cast<char>((value >> 8) & 0xff));
  out->push_back(static_cast<char>(value & 0xff));
}

void PutU32(uint32_t value, std::string* out) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xff));
  }
}

void PutU64(uint64_t value, std::string* out) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xff));
  }
}

void PutBytes32(const std::string& value, std::string* out) {
  PutU32(static_cast<uint32_t>(value.size()), out);
  out->append(value);
}

class BinaryReader {
 public:
  explicit BinaryReader(const Slice& input)
      : data_(reinterpret_cast<const uint8_t*>(input.data())),
        size_(input.size()) {}

  bool Bytes(size_t count, std::string* value) {
    if (count > size_ - pos_) return false;
    value->assign(reinterpret_cast<const char*>(data_ + pos_), count);
    pos_ += count;
    return true;
  }

  bool Raw(size_t count, uint8_t* value) {
    if (count > size_ - pos_) return false;
    std::memcpy(value, data_ + pos_, count);
    pos_ += count;
    return true;
  }

  bool U8(uint8_t* value) {
    if (pos_ == size_) return false;
    *value = data_[pos_++];
    return true;
  }

  bool U16(uint16_t* value) {
    if (2 > size_ - pos_) return false;
    *value = static_cast<uint16_t>((data_[pos_] << 8) | data_[pos_ + 1]);
    pos_ += 2;
    return true;
  }

  bool U32(uint32_t* value) {
    if (4 > size_ - pos_) return false;
    *value = 0;
    for (int i = 0; i < 4; ++i) *value = (*value << 8) | data_[pos_++];
    return true;
  }

  bool U64(uint64_t* value) {
    if (8 > size_ - pos_) return false;
    *value = 0;
    for (int i = 0; i < 8; ++i) *value = (*value << 8) | data_[pos_++];
    return true;
  }

  bool Bytes32(std::string* value) {
    uint32_t size = 0;
    return U32(&size) && Bytes(size, value);
  }

  bool Done() const { return pos_ == size_; }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
};

struct FormatGuard {
  uint16_t schema_version = 0;
  uint16_t minimum_reader_operand_version = 0;
  uint16_t writer_version = 0;
};

std::string EncodeFormatGuard() {
  std::string encoded(kFormatGuardMagic, sizeof(kFormatGuardMagic) - 1);
  PutU16(kFormatGuardSchemaVersion, &encoded);
  PutU16(kPatchOperandVersion, &encoded);
  PutU16(kWriterVersion, &encoded);
  return encoded;
}

bool DecodeFormatGuard(const Slice& encoded, FormatGuard* guard) {
  BinaryReader reader(encoded);
  std::string magic;
  return reader.Bytes(sizeof(kFormatGuardMagic) - 1, &magic) &&
         magic == std::string(kFormatGuardMagic,
                              sizeof(kFormatGuardMagic) - 1) &&
         reader.U16(&guard->schema_version) &&
         reader.U16(&guard->minimum_reader_operand_version) &&
         reader.U16(&guard->writer_version) && reader.Done();
}

bool IsFormatGuardKey(const Slice& key) {
  return key.compare(Slice(kFormatGuardKey, sizeof(kFormatGuardKey) - 1)) == 0;
}

enum class PatchKind : uint8_t { kInsert = 1, kDelete = 2, kReplace = 3 };

struct Patch {
  PatchKind kind = PatchKind::kReplace;
  uint64_t expected_revision = 0;
  std::optional<uint64_t> expected_epoch;
  std::optional<uint64_t> expected_generation;
  std::optional<Hash> expected_hash;
  uint64_t start = 0;
  uint64_t end = 0;
  bool has_expected_old = false;
  std::string expected_old;
  std::string replacement;
  std::string request_id;
  uint32_t compound_hunk_index = 0;
  uint32_t compound_hunk_count = 1;
};

struct StateIdentity {
  uint64_t epoch = 0;
  uint64_t generation = 0;
  uint64_t revision = 0;
  Hash hash{};
};

enum class MutationOperation : uint8_t {
  kPut = 1,
  kPatch = 2,
  kRebase = 3,
  kDelete = 4,
};

struct MutationReplay {
  MutationOperation operation = MutationOperation::kPut;
  uint64_t document_epoch = 0;
  std::string document_key;
  std::string request_id;
  Hash request_digest{};
  bool has_source = false;
  bool source_deleted = false;
  StateIdentity source;
  bool target_deleted = false;
  StateIdentity target;
  std::string coordinate_system;
  uint64_t request_start = 0;
  uint64_t request_end = 0;
  bool has_expected_old = false;
  Hash expected_old_hash{};
  Hash replacement_hash{};
  bool has_result_hash = false;
  Hash result_hash{};
  bool arm_natural_rebase_after_patch = false;
  bool has_expected_epoch = false;
  uint64_t expected_epoch = 0;
  bool has_expected_generation = false;
  uint64_t expected_generation = 0;
  bool has_expected_hash = false;
  Hash expected_hash{};
};

const char* MutationOperationName(MutationOperation operation) {
  switch (operation) {
    case MutationOperation::kPut:
      return "put";
    case MutationOperation::kPatch:
      return "patch";
    case MutationOperation::kRebase:
      return "rebase";
    case MutationOperation::kDelete:
      return "delete";
  }
  return "unknown";
}

void EncodeReplayIdentity(const StateIdentity& identity, std::string* out) {
  PutU64(identity.epoch, out);
  PutU64(identity.generation, out);
  PutU64(identity.revision, out);
  out->append(reinterpret_cast<const char*>(identity.hash.data()),
              identity.hash.size());
}

bool DecodeReplayIdentity(BinaryReader* reader, StateIdentity* identity) {
  return reader->U64(&identity->epoch) &&
         reader->U64(&identity->generation) &&
         reader->U64(&identity->revision) &&
         reader->Raw(identity->hash.size(), identity->hash.data());
}

std::string EncodeMutationReplay(const MutationReplay& replay) {
  std::string encoded(kMutationReplayMagic,
                      sizeof(kMutationReplayMagic) - 1);
  PutU16(kMutationReplayVersion, &encoded);
  encoded.push_back(static_cast<char>(replay.operation));
  uint8_t flags = 0;
  if (replay.has_source) flags |= 1;
  if (replay.source_deleted) flags |= 2;
  if (replay.target_deleted) flags |= 4;
  if (replay.has_expected_old) flags |= 8;
  if (replay.has_result_hash) flags |= 16;
  if (replay.arm_natural_rebase_after_patch) flags |= 32;
  encoded.push_back(static_cast<char>(flags));
  uint8_t expectation_flags = 0;
  if (replay.has_expected_epoch) expectation_flags |= 1;
  if (replay.has_expected_generation) expectation_flags |= 2;
  if (replay.has_expected_hash) expectation_flags |= 4;
  encoded.push_back(static_cast<char>(expectation_flags));
  PutU64(replay.document_epoch, &encoded);
  encoded.append(reinterpret_cast<const char*>(replay.request_digest.data()),
                 replay.request_digest.size());
  EncodeReplayIdentity(replay.source, &encoded);
  EncodeReplayIdentity(replay.target, &encoded);
  PutBytes32(replay.document_key, &encoded);
  PutBytes32(replay.request_id, &encoded);
  PutBytes32(replay.coordinate_system, &encoded);
  PutU64(replay.request_start, &encoded);
  PutU64(replay.request_end, &encoded);
  encoded.append(
      reinterpret_cast<const char*>(replay.expected_old_hash.data()),
      replay.expected_old_hash.size());
  encoded.append(reinterpret_cast<const char*>(replay.replacement_hash.data()),
                 replay.replacement_hash.size());
  encoded.append(reinterpret_cast<const char*>(replay.result_hash.data()),
                 replay.result_hash.size());
  PutU64(replay.expected_epoch, &encoded);
  PutU64(replay.expected_generation, &encoded);
  encoded.append(reinterpret_cast<const char*>(replay.expected_hash.data()),
                 replay.expected_hash.size());
  return encoded;
}

bool DecodeMutationReplay(const Slice& encoded, MutationReplay* replay) {
  BinaryReader reader(encoded);
  std::string magic;
  uint16_t version = 0;
  uint8_t operation = 0;
  uint8_t flags = 0;
  uint8_t expectation_flags = 0;
  if (!reader.Bytes(sizeof(kMutationReplayMagic) - 1, &magic) ||
      magic != std::string(kMutationReplayMagic,
                           sizeof(kMutationReplayMagic) - 1) ||
      !reader.U16(&version) || version != kMutationReplayVersion ||
      !reader.U8(&operation) ||
      operation < static_cast<uint8_t>(MutationOperation::kPut) ||
      operation > static_cast<uint8_t>(MutationOperation::kDelete) ||
      !reader.U8(&flags) || (flags & ~63) != 0 ||
      !reader.U8(&expectation_flags) || (expectation_flags & ~7) != 0 ||
      !reader.U64(&replay->document_epoch) ||
      !reader.Raw(replay->request_digest.size(),
                  replay->request_digest.data()) ||
      !DecodeReplayIdentity(&reader, &replay->source) ||
      !DecodeReplayIdentity(&reader, &replay->target) ||
      !reader.Bytes32(&replay->document_key) ||
      !reader.Bytes32(&replay->request_id) ||
      !reader.Bytes32(&replay->coordinate_system) ||
      !reader.U64(&replay->request_start) ||
      !reader.U64(&replay->request_end) ||
      !reader.Raw(replay->expected_old_hash.size(),
                  replay->expected_old_hash.data()) ||
      !reader.Raw(replay->replacement_hash.size(),
                  replay->replacement_hash.data()) ||
      !reader.Raw(replay->result_hash.size(), replay->result_hash.data()) ||
      !reader.U64(&replay->expected_epoch) ||
      !reader.U64(&replay->expected_generation) ||
      !reader.Raw(replay->expected_hash.size(), replay->expected_hash.data()) ||
      !reader.Done()) {
    return false;
  }
  replay->operation = static_cast<MutationOperation>(operation);
  replay->has_source = (flags & 1) != 0;
  replay->source_deleted = (flags & 2) != 0;
  replay->target_deleted = (flags & 4) != 0;
  replay->has_expected_old = (flags & 8) != 0;
  replay->has_result_hash = (flags & 16) != 0;
  replay->arm_natural_rebase_after_patch = (flags & 32) != 0;
  replay->has_expected_epoch = (expectation_flags & 1) != 0;
  replay->has_expected_generation = (expectation_flags & 2) != 0;
  replay->has_expected_hash = (expectation_flags & 4) != 0;
  if (replay->document_epoch == 0 || replay->request_id.empty() ||
      replay->document_key.empty() || replay->target.epoch == 0 ||
      replay->target.generation == 0 || replay->target.revision == 0 ||
      replay->target.epoch != replay->document_epoch ||
      (replay->has_source &&
       (replay->source.epoch == 0 || replay->source.generation == 0 ||
        replay->source.revision == 0)) ||
      (!replay->has_source && replay->source_deleted) ||
      (replay->operation == MutationOperation::kPatch &&
       replay->coordinate_system != "byte" &&
       replay->coordinate_system != "char" &&
       replay->coordinate_system != "document" &&
       replay->coordinate_system != "compound-document") ||
      (replay->operation == MutationOperation::kPatch &&
       replay->request_start > replay->request_end) ||
      (replay->has_expected_epoch &&
       replay->expected_epoch != replay->document_epoch) ||
      (replay->has_expected_generation && replay->expected_generation == 0)) {
    return false;
  }
  return true;
}

struct DocumentState {
  bool deleted = false;
  uint64_t epoch = 1;
  uint64_t revision = 0;
  uint64_t generation = 1;
  uint64_t base_revision = 0;
  Hash latest_hash{};
  std::string base;
  std::vector<Patch> patches;
  std::string last_request_id;
  bool natural_rebase_intent = false;
  bool rebase_publication_pending = false;
  uint64_t policy_patch_bytes = 0;
  StateIdentity natural_rebase_source;
  StateIdentity rebase_publication_source;
};

StateIdentity IdentityOf(const DocumentState& state) {
  StateIdentity identity;
  identity.epoch = state.epoch;
  identity.generation = state.generation;
  identity.revision = state.revision;
  identity.hash = state.latest_hash;
  return identity;
}

void EncodePatch(const Patch& patch, std::string* out,
                 bool include_compound_metadata) {
  out->push_back(static_cast<char>(patch.kind));
  uint8_t flags = 0;
  if (patch.expected_epoch.has_value()) flags |= 1;
  if (patch.expected_generation.has_value()) flags |= 2;
  if (patch.expected_hash.has_value()) flags |= 4;
  if (patch.has_expected_old) flags |= 8;
  out->push_back(static_cast<char>(flags));
  PutU64(patch.expected_revision, out);
  PutU64(patch.expected_epoch.value_or(0), out);
  PutU64(patch.expected_generation.value_or(0), out);
  Hash zero{};
  const Hash& hash = patch.expected_hash.has_value() ? *patch.expected_hash : zero;
  out->append(reinterpret_cast<const char*>(hash.data()), hash.size());
  PutU64(patch.start, out);
  PutU64(patch.end, out);
  PutBytes32(patch.expected_old, out);
  PutBytes32(patch.replacement, out);
  PutBytes32(patch.request_id, out);
  if (include_compound_metadata) {
    PutU32(patch.compound_hunk_index, out);
    PutU32(patch.compound_hunk_count, out);
  }
}

bool DecodePatch(BinaryReader* reader, Patch* patch,
                 bool include_compound_metadata) {
  uint8_t kind = 0;
  uint8_t flags = 0;
  uint64_t epoch = 0;
  uint64_t generation = 0;
  Hash hash{};
  if (!reader->U8(&kind) || !reader->U8(&flags) ||
      !reader->U64(&patch->expected_revision) || !reader->U64(&epoch) ||
      !reader->U64(&generation) || !reader->Raw(hash.size(), hash.data()) ||
      !reader->U64(&patch->start) || !reader->U64(&patch->end) ||
      !reader->Bytes32(&patch->expected_old) ||
      !reader->Bytes32(&patch->replacement) ||
      !reader->Bytes32(&patch->request_id)) {
    return false;
  }
  if (kind < static_cast<uint8_t>(PatchKind::kInsert) ||
      kind > static_cast<uint8_t>(PatchKind::kReplace) || (flags & ~15) != 0) {
    return false;
  }
  patch->kind = static_cast<PatchKind>(kind);
  if ((flags & 1) != 0) patch->expected_epoch = epoch;
  if ((flags & 2) != 0) patch->expected_generation = generation;
  if ((flags & 4) != 0) patch->expected_hash = hash;
  patch->has_expected_old = (flags & 8) != 0;
  if (include_compound_metadata) {
    if (!reader->U32(&patch->compound_hunk_index) ||
        !reader->U32(&patch->compound_hunk_count)) {
      return false;
    }
  } else {
    patch->compound_hunk_index = 0;
    patch->compound_hunk_count = 1;
  }
  return !patch->request_id.empty() && patch->compound_hunk_count != 0 &&
         patch->compound_hunk_count <= kMaxCompoundHunks &&
         patch->compound_hunk_index < patch->compound_hunk_count;
}

struct PatchOperand {
  std::vector<Patch> patches;
  bool arm_natural_rebase_after_patches = false;
};

std::string EncodeOperand(const std::vector<Patch>& patches,
                          bool arm_natural_rebase_after_patches = false) {
  std::string out(kOperandMagic, sizeof(kOperandMagic) - 1);
  PutU16(kPatchOperandVersion, &out);
  PutU32(static_cast<uint32_t>(patches.size()), &out);
  for (const Patch& patch : patches) EncodePatch(patch, &out, true);
  out.push_back(static_cast<char>(arm_natural_rebase_after_patches ? 1 : 0));
  return out;
}

bool DecodeOperand(const Slice& encoded, PatchOperand* operand) {
  BinaryReader reader(encoded);
  std::string magic;
  uint16_t version = 0;
  uint32_t count = 0;
  if (!reader.Bytes(sizeof(kOperandMagic) - 1, &magic) ||
      magic != std::string(kOperandMagic, sizeof(kOperandMagic) - 1) ||
      !reader.U16(&version) ||
      (version != 1 && version != 2 && version != 3 &&
       version != kPatchOperandVersion) ||
      !reader.U32(&count) || count > kMaxPatchCount) {
    return false;
  }
  operand->patches.clear();
  operand->patches.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    Patch patch;
    if (!DecodePatch(&reader, &patch, version == kPatchOperandVersion)) {
      return false;
    }
    operand->patches.push_back(std::move(patch));
  }
  operand->arm_natural_rebase_after_patches = false;
  if (version >= 3) {
    uint8_t flags = 0;
    if (!reader.U8(&flags) || (flags & ~1) != 0) return false;
    operand->arm_natural_rebase_after_patches = (flags & 1) != 0;
  }
  return reader.Done();
}

void EncodeStateIdentity(const StateIdentity& identity, std::string* out) {
  PutU64(identity.epoch, out);
  PutU64(identity.generation, out);
  PutU64(identity.revision, out);
  out->append(reinterpret_cast<const char*>(identity.hash.data()),
              identity.hash.size());
}

bool DecodeStateIdentity(BinaryReader* reader, StateIdentity* identity) {
  return reader->U64(&identity->epoch) &&
         reader->U64(&identity->generation) &&
         reader->U64(&identity->revision) &&
         reader->Raw(identity->hash.size(), identity->hash.data());
}

bool ValidStateIdentity(const StateIdentity& identity) {
  return identity.epoch != 0 && identity.generation != 0 &&
         identity.revision != 0;
}

std::string EncodeState(const DocumentState& state) {
  std::string out(kStateMagic, sizeof(kStateMagic) - 1);
  PutU16(kRepresentationVersion, &out);
  uint16_t flags = state.deleted ? 1 : 0;
  if (state.natural_rebase_intent) flags |= 2;
  if (state.rebase_publication_pending) flags |= 4;
  PutU16(flags, &out);
  PutU64(state.epoch, &out);
  PutU64(state.revision, &out);
  PutU64(state.generation, &out);
  PutU64(state.base_revision, &out);
  out.append(reinterpret_cast<const char*>(state.latest_hash.data()),
             state.latest_hash.size());
  PutBytes32(state.last_request_id, &out);
  PutU64(state.base.size(), &out);
  out.append(state.base);
  PutU32(static_cast<uint32_t>(state.patches.size()), &out);
  for (const Patch& patch : state.patches) EncodePatch(patch, &out, true);
  PutU64(state.policy_patch_bytes, &out);
  EncodeStateIdentity(state.natural_rebase_source, &out);
  EncodeStateIdentity(state.rebase_publication_source, &out);
  return out;
}

bool DecodeState(const Slice& encoded, DocumentState* state) {
  BinaryReader reader(encoded);
  std::string magic;
  uint16_t version = 0;
  uint16_t flags = 0;
  uint64_t base_size = 0;
  uint32_t patch_count = 0;
  if (!reader.Bytes(sizeof(kStateMagic) - 1, &magic) ||
      magic != std::string(kStateMagic, sizeof(kStateMagic) - 1) ||
      !reader.U16(&version) ||
      (version != 1 && version != 2 && version != kRepresentationVersion) ||
      !reader.U16(&flags) ||
      (flags & static_cast<uint16_t>(version == 1 ? ~1 : ~7)) != 0 ||
      !reader.U64(&state->epoch) || !reader.U64(&state->revision) ||
      !reader.U64(&state->generation) ||
      !reader.U64(&state->base_revision) ||
      !reader.Raw(state->latest_hash.size(), state->latest_hash.data()) ||
      !reader.Bytes32(&state->last_request_id) || !reader.U64(&base_size) ||
      base_size > kMaxDocumentBytes ||
      !reader.Bytes(static_cast<size_t>(base_size), &state->base) ||
      !reader.U32(&patch_count) || patch_count > kMaxPatchCount) {
    return false;
  }
  state->deleted = (flags & 1) != 0;
  state->patches.clear();
  state->patches.reserve(patch_count);
  for (uint32_t i = 0; i < patch_count; ++i) {
    Patch patch;
    if (!DecodePatch(&reader, &patch,
                     version == kRepresentationVersion)) {
      return false;
    }
    state->patches.push_back(std::move(patch));
  }
  if (version >= 2) {
    if (!reader.U64(&state->policy_patch_bytes) ||
        !DecodeStateIdentity(&reader, &state->natural_rebase_source) ||
        !DecodeStateIdentity(&reader, &state->rebase_publication_source)) {
      return false;
    }
    state->natural_rebase_intent = (flags & 2) != 0;
    state->rebase_publication_pending = (flags & 4) != 0;
  } else {
    state->policy_patch_bytes = 0;
    state->natural_rebase_source = StateIdentity{};
    state->rebase_publication_source = StateIdentity{};
    state->natural_rebase_intent = false;
    state->rebase_publication_pending = false;
  }
  return reader.Done() && state->epoch != 0 && state->generation != 0 &&
         state->base_revision <= state->revision &&
         (!state->natural_rebase_intent ||
          ValidStateIdentity(state->natural_rebase_source)) &&
         (!state->rebase_publication_pending ||
          ValidStateIdentity(state->rebase_publication_source));
}

struct ProjectionBlock {
  size_t ordinal = 0;
  size_t base_start = 0;
  size_t base_end = 0;
  size_t current_start = 0;
  size_t current_end = 0;
  bool affected = false;
  uint64_t latest_revision = 0;
  std::string block_id;
};

struct ReadProjection {
  std::string latest;
  std::string ordered_patches_json;
  uint64_t patch_replay_steps = 0;
  uint64_t logical_revision_count = 0;
  uint64_t compound_revision_count = 0;
  uint64_t hunk_count = 0;
  uint64_t history_removed_bytes = 0;
  uint64_t history_replacement_bytes = 0;
  uint64_t ordered_patch_serializations = 0;
  bool ordered_json_requested = false;
  bool overlay_requested = false;
  bool overlay_supported = true;
  size_t unsupported_patch_index = 0;
  std::string unsupported_reason_code;
  std::string unsupported_reason;
  std::vector<ProjectionBlock> blocks;
};

bool SameCompoundHeader(const Patch& first, const Patch& other) {
  return first.expected_revision == other.expected_revision &&
         first.expected_epoch == other.expected_epoch &&
         first.expected_generation == other.expected_generation &&
         first.expected_hash == other.expected_hash &&
         first.request_id == other.request_id &&
         first.compound_hunk_count == other.compound_hunk_count;
}

bool CollectCompoundGroup(const std::vector<Patch>& patches, size_t start,
                          std::vector<const Patch*>* group,
                          std::string* error) {
  group->clear();
  if (start >= patches.size()) {
    *error = "compound patch group starts outside the Patch chain";
    return false;
  }
  const Patch& first = patches[start];
  const size_t count = first.compound_hunk_count;
  if (first.compound_hunk_index != 0 || count == 0 ||
      count > kMaxCompoundHunks || start + count > patches.size()) {
    *error = "compound patch group metadata is incomplete";
    return false;
  }
  for (size_t index = 0; index < count; ++index) {
    const Patch& patch = patches[start + index];
    if (!SameCompoundHeader(first, patch) ||
        patch.compound_hunk_index != index) {
      *error = "compound patch group metadata is inconsistent";
      return false;
    }
    group->push_back(&patch);
  }
  return true;
}

bool ApplyCompoundToContent(const std::vector<const Patch*>& group,
                            const std::string& current, std::string* next,
                            std::string* error) {
  if (group.empty()) {
    *error = "compound patch group is empty";
    return false;
  }
  next->clear();
  next->reserve(current.size());
  size_t cursor = 0;
  for (const Patch* raw : group) {
    const Patch& patch = *raw;
    if (patch.start > patch.end || patch.end > current.size() ||
        patch.start < cursor || !IsUtf8Boundary(current, patch.start) ||
        !IsUtf8Boundary(current, patch.end)) {
      *error = "compound hunk ranges are not ordered disjoint UTF-8 boundaries";
      return false;
    }
    const std::string old = current.substr(
        static_cast<size_t>(patch.start),
        static_cast<size_t>(patch.end - patch.start));
    if (patch.has_expected_old && old != patch.expected_old) {
      *error = "compound hunk expected bytes do not match the source snapshot";
      return false;
    }
    if (patch.kind == PatchKind::kInsert && patch.start != patch.end) {
      *error = "compound insert requires start_byte == end_byte";
      return false;
    }
    if (patch.kind == PatchKind::kDelete && !patch.replacement.empty()) {
      *error = "compound delete requires an empty replacement";
      return false;
    }
    next->append(current, cursor, static_cast<size_t>(patch.start) - cursor);
    next->append(patch.replacement);
    cursor = static_cast<size_t>(patch.end);
  }
  next->append(current, cursor, current.size() - cursor);
  if (next->size() > kMaxDocumentBytes || !IsValidUtf8(*next)) {
    *error = "compound patch result is not a valid bounded UTF-8 document";
    return false;
  }
  return true;
}

std::string PatchKindName(PatchKind kind);

std::string ProjectionBlockId(const DocumentState& state, size_t ordinal,
                              size_t start, size_t end) {
  std::string material("rocks-kv-latest-block-v1\0", 25);
  PutU64(state.epoch, &material);
  PutU64(state.generation, &material);
  PutU64(state.base_revision, &material);
  PutU64(static_cast<uint64_t>(ordinal), &material);
  PutU64(static_cast<uint64_t>(start), &material);
  PutU64(static_cast<uint64_t>(end), &material);
  const Hash base_hash = Sha256(state.base.substr(start, end - start));
  material.append(reinterpret_cast<const char*>(base_hash.data()),
                  base_hash.size());
  return "base-" + HashHex(Sha256(material));
}

void InitializeProjectionBlocks(const DocumentState& state,
                                ReadProjection* projection) {
  size_t start = 0;
  size_t ordinal = 0;
  while (true) {
    const size_t delimiter = state.base.find("\n\n", start);
    const size_t end = delimiter == std::string::npos ? state.base.size()
                                                      : delimiter;
    ProjectionBlock block;
    block.ordinal = ordinal++;
    block.base_start = block.current_start = start;
    block.base_end = block.current_end = end;
    block.latest_revision = state.base_revision;
    block.block_id = ProjectionBlockId(state, block.ordinal, start, end);
    projection->blocks.push_back(std::move(block));
    if (delimiter == std::string::npos) break;
    start = delimiter + 2;
  }
}

void MarkOverlayUnsupported(ReadProjection* projection, size_t patch_index,
                            const char* reason_code,
                            const char* reason) {
  if (!projection->overlay_supported) return;
  projection->overlay_supported = false;
  projection->unsupported_patch_index = patch_index;
  projection->unsupported_reason_code = reason_code;
  projection->unsupported_reason = reason;
}

void ObserveOverlayPatch(const Patch& patch, size_t patch_index,
                         const std::string& current,
                         ReadProjection* projection) {
  if (!projection->overlay_supported) return;
  std::vector<size_t> matches;
  for (size_t i = 0; i < projection->blocks.size(); ++i) {
    const ProjectionBlock& block = projection->blocks[i];
    const bool within = patch.start == patch.end
                            ? patch.start >= block.current_start &&
                                  patch.start <= block.current_end
                            : patch.start >= block.current_start &&
                                  patch.end <= block.current_end;
    if (within) matches.push_back(i);
  }
  if (matches.size() != 1) {
    MarkOverlayUnsupported(
        projection, patch_index,
        matches.empty() ? "PATCH_TOUCHES_SEPARATOR_OR_CROSSES_BLOCK"
                        : "AMBIGUOUS_BLOCK_BOUNDARY",
        matches.empty()
            ? "patch touches a paragraph separator or crosses base blocks"
            : "zero-width patch belongs to more than one base block");
    return;
  }
  const size_t block_index = matches.front();
  ProjectionBlock& block = projection->blocks[block_index];
  std::string block_content = current.substr(
      block.current_start, block.current_end - block.current_start);
  const size_t local_start = static_cast<size_t>(patch.start) -
                             block.current_start;
  const size_t local_end = static_cast<size_t>(patch.end) -
                           block.current_start;
  block_content.replace(local_start, local_end - local_start,
                        patch.replacement);
  if (block_content.find("\n\n") != std::string::npos) {
    MarkOverlayUnsupported(
        projection, patch_index, "PATCH_SPLITS_BLOCK",
        "patch result introduces a paragraph separator inside a base block");
    return;
  }
  const size_t removed = static_cast<size_t>(patch.end - patch.start);
  const int64_t delta = static_cast<int64_t>(patch.replacement.size()) -
                        static_cast<int64_t>(removed);
  block.current_end = static_cast<size_t>(
      static_cast<int64_t>(block.current_end) + delta);
  block.affected = true;
  block.latest_revision = patch.expected_revision + 1;
  for (size_t i = block_index + 1; i < projection->blocks.size(); ++i) {
    projection->blocks[i].current_start = static_cast<size_t>(
        static_cast<int64_t>(projection->blocks[i].current_start) + delta);
    projection->blocks[i].current_end = static_cast<size_t>(
        static_cast<int64_t>(projection->blocks[i].current_end) + delta);
  }
}

bool ReconstructOverlay(const DocumentState& state,
                        const ReadProjection& projection,
                        std::string* reconstructed) {
  reconstructed->clear();
  size_t base_cursor = 0;
  for (const ProjectionBlock& block : projection.blocks) {
    if (block.base_start < base_cursor || block.base_end < block.base_start ||
        block.base_end > state.base.size() ||
        block.current_end < block.current_start ||
        block.current_end > projection.latest.size()) {
      return false;
    }
    reconstructed->append(state.base, base_cursor,
                          block.base_start - base_cursor);
    if (block.affected) {
      reconstructed->append(projection.latest, block.current_start,
                            block.current_end - block.current_start);
    } else {
      reconstructed->append(state.base, block.base_start,
                            block.base_end - block.base_start);
    }
    base_cursor = block.base_end;
  }
  reconstructed->append(state.base, base_cursor,
                        state.base.size() - base_cursor);
  return true;
}

bool BuildReadProjection(const DocumentState& state,
                         bool build_ordered_json,
                         bool build_latest_blocks,
                         ReadProjection* projection, std::string* error) {
  if (state.deleted) {
    *error = "document is deleted";
    return false;
  }
  projection->latest = state.base;
  projection->ordered_patches_json = build_ordered_json ? "[" : "";
  projection->patch_replay_steps = 0;
  projection->logical_revision_count = 0;
  projection->compound_revision_count = 0;
  projection->hunk_count = 0;
  projection->history_removed_bytes = 0;
  projection->history_replacement_bytes = 0;
  projection->ordered_patch_serializations = 0;
  projection->ordered_json_requested = build_ordered_json;
  projection->overlay_requested = build_latest_blocks;
  projection->overlay_supported = true;
  projection->blocks.clear();
  if (build_latest_blocks) InitializeProjectionBlocks(state, projection);
  size_t patch_index = 0;
  while (patch_index < state.patches.size()) {
    std::vector<const Patch*> group;
    if (!CollectCompoundGroup(state.patches, patch_index, &group, error)) {
      return false;
    }
    const std::string source_snapshot = projection->latest;
    for (size_t group_index = 0; group_index < group.size(); ++group_index) {
      const Patch& patch = *group[group_index];
      if (patch.start > patch.end || patch.end > source_snapshot.size() ||
          !IsUtf8Boundary(source_snapshot, patch.start) ||
          !IsUtf8Boundary(source_snapshot, patch.end)) {
        *error = "stored patch has invalid UTF-8 byte boundaries";
        return false;
      }
      if (build_ordered_json) {
        if (patch_index + group_index != 0) {
          projection->ordered_patches_json.push_back(',');
        }
        const std::string removed = source_snapshot.substr(
            static_cast<size_t>(patch.start),
            static_cast<size_t>(patch.end - patch.start));
        projection->ordered_patches_json +=
            "{\"compound_hunk_count\":" +
            std::to_string(patch.compound_hunk_count) +
            ",\"compound_hunk_index\":" +
            std::to_string(patch.compound_hunk_index) +
            ",\"end_byte\":" + std::to_string(patch.end) +
            ",\"expected_revision\":" +
            std::to_string(patch.expected_revision) + ",\"kind\":" +
            JsonEscape(PatchKindName(patch.kind)) +
            ",\"removed_base64\":" + JsonEscape(Base64Encode(removed)) +
            ",\"replacement_base64\":" +
            JsonEscape(Base64Encode(patch.replacement)) +
            ",\"request_id\":" + JsonEscape(patch.request_id) +
            ",\"start_byte\":" + std::to_string(patch.start) + "}";
        ++projection->ordered_patch_serializations;
      }
      projection->history_removed_bytes += patch.end - patch.start;
      projection->history_replacement_bytes += patch.replacement.size();
    }
    if (build_latest_blocks) {
      // Original-snapshot coordinates remain valid when the group is replayed
      // from the highest byte offset to the lowest.  This lets the existing
      // block provenance machinery observe each real hunk without inventing
      // sequential coordinates.
      std::string overlay_current = source_snapshot;
      for (size_t reverse = group.size(); reverse != 0; --reverse) {
        const Patch& patch = *group[reverse - 1];
        ObserveOverlayPatch(patch, patch_index + reverse - 1,
                            overlay_current, projection);
        overlay_current.replace(
            static_cast<size_t>(patch.start),
            static_cast<size_t>(patch.end - patch.start), patch.replacement);
      }
    }
    std::string next;
    if (!ApplyCompoundToContent(group, source_snapshot, &next, error)) {
      return false;
    }
    projection->latest = std::move(next);
    projection->patch_replay_steps += group.size();
    projection->hunk_count += group.size();
    ++projection->logical_revision_count;
    if (group.size() > 1) ++projection->compound_revision_count;
    patch_index += group.size();
  }
  if (build_ordered_json) projection->ordered_patches_json.push_back(']');
  if (!IsValidUtf8(projection->latest)) {
    *error = "stored patches produced invalid UTF-8";
    return false;
  }
  if (Sha256(projection->latest) != state.latest_hash) {
    *error = "stored latest_content_hash mismatch";
    return false;
  }
  if (build_latest_blocks && projection->overlay_supported) {
    std::string reconstructed;
    if (!ReconstructOverlay(state, *projection, &reconstructed) ||
        reconstructed != projection->latest) {
      MarkOverlayUnsupported(
          projection, state.patches.size(),
          "OVERLAY_RECONSTRUCTION_MISMATCH",
          "base plus affected blocks did not reconstruct the latest content");
    }
  }
  return true;
}

bool Materialize(const DocumentState& state, std::string* latest,
                 std::string* error) {
  ReadProjection projection;
  if (!BuildReadProjection(state, false, false, &projection, error)) {
    return false;
  }
  *latest = std::move(projection.latest);
  return true;
}

bool SamePatch(const Patch& a, const Patch& b) {
  return a.kind == b.kind && a.expected_revision == b.expected_revision &&
         a.expected_epoch == b.expected_epoch &&
         a.expected_generation == b.expected_generation &&
         a.expected_hash == b.expected_hash && a.start == b.start &&
         a.end == b.end && a.has_expected_old == b.has_expected_old &&
         a.expected_old == b.expected_old &&
         a.replacement == b.replacement && a.request_id == b.request_id &&
         a.compound_hunk_index == b.compound_hunk_index &&
         a.compound_hunk_count == b.compound_hunk_count;
}

void AppendOptionalUint(const std::optional<uint64_t>& value,
                        std::string* material) {
  material->push_back(static_cast<char>(value.has_value() ? 1 : 0));
  PutU64(value.value_or(0), material);
}

void AppendOptionalHash(const std::optional<Hash>& value,
                        std::string* material) {
  material->push_back(static_cast<char>(value.has_value() ? 1 : 0));
  Hash zero{};
  const Hash& hash = value.has_value() ? *value : zero;
  material->append(reinterpret_cast<const char*>(hash.data()), hash.size());
}

Hash PutRequestDigest(const std::string& key, const std::string& content) {
  std::string material("put\0", 4);
  PutBytes32(key, &material);
  const Hash content_hash = Sha256(content);
  material.append(reinterpret_cast<const char*>(content_hash.data()),
                  content_hash.size());
  return Sha256(material);
}

Hash PatchRequestDigest(const std::string& key, const Patch& patch,
                        const std::string& coordinate_system,
                        uint64_t request_start, uint64_t request_end,
                        const std::optional<Hash>& result_hash) {
  std::string material("patch\0", 6);
  PutBytes32(key, &material);
  material.push_back(static_cast<char>(patch.kind));
  PutU64(patch.expected_revision, &material);
  AppendOptionalUint(patch.expected_epoch, &material);
  AppendOptionalUint(patch.expected_generation, &material);
  AppendOptionalHash(patch.expected_hash, &material);
  PutU64(patch.start, &material);
  PutU64(patch.end, &material);
  material.push_back(static_cast<char>(patch.has_expected_old ? 1 : 0));
  const Hash expected_old_hash = Sha256(patch.expected_old);
  material.append(reinterpret_cast<const char*>(expected_old_hash.data()),
                  expected_old_hash.size());
  const Hash replacement_hash = Sha256(patch.replacement);
  material.append(reinterpret_cast<const char*>(replacement_hash.data()),
                  replacement_hash.size());
  PutBytes32(coordinate_system, &material);
  PutU64(request_start, &material);
  PutU64(request_end, &material);
  AppendOptionalHash(result_hash, &material);
  return Sha256(material);
}

NativeResult DecodeCompoundHunks(const std::string& encoded,
                                 std::vector<Patch>* patches) {
  BinaryReader reader{Slice(encoded)};
  std::string magic;
  uint16_t version = 0;
  uint32_t count = 0;
  if (!reader.Bytes(sizeof(kCompoundHunksMagic) - 1, &magic) ||
      magic != std::string(kCompoundHunksMagic,
                           sizeof(kCompoundHunksMagic) - 1) ||
      !reader.U16(&version) || version != kCompoundHunksVersion ||
      !reader.U32(&count) || count == 0 || count > kMaxCompoundHunks) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_COMPOUND_HUNKS",
                 "compound hunk payload has an invalid header");
  }
  patches->clear();
  patches->reserve(count);
  uint64_t cursor = 0;
  for (uint32_t index = 0; index < count; ++index) {
    Patch patch;
    if (!reader.U64(&patch.start) || !reader.U64(&patch.end) ||
        !reader.Bytes32(&patch.expected_old) ||
        !reader.Bytes32(&patch.replacement)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_COMPOUND_HUNKS",
                   "compound hunk payload is truncated");
    }
    if (patch.start > patch.end || patch.start < cursor ||
        !IsValidUtf8(patch.expected_old) ||
        !IsValidUtf8(patch.replacement)) {
      return Error(
          REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_COMPOUND_HUNKS",
          "compound hunks must be ordered disjoint ranges with UTF-8 payloads");
    }
    patch.has_expected_old = true;
    patch.compound_hunk_index = index;
    patch.compound_hunk_count = count;
    if (patch.start == patch.end && !patch.replacement.empty()) {
      patch.kind = PatchKind::kInsert;
    } else if (patch.start != patch.end && patch.replacement.empty()) {
      patch.kind = PatchKind::kDelete;
    } else {
      patch.kind = PatchKind::kReplace;
    }
    cursor = patch.end;
    patches->push_back(std::move(patch));
  }
  if (!reader.Done()) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_COMPOUND_HUNKS",
                 "compound hunk payload contains trailing bytes");
  }
  return Ok("{}");
}

Hash CompoundPatchRequestDigest(
    const std::string& key, const std::string& encoded_hunks,
    uint64_t expected_revision, uint64_t expected_epoch,
    const std::optional<uint64_t>& expected_generation,
    const std::optional<Hash>& expected_hash,
    const std::optional<Hash>& result_hash) {
  std::string material("patch-multi\0", 12);
  PutBytes32(key, &material);
  PutU64(expected_revision, &material);
  PutU64(expected_epoch, &material);
  AppendOptionalUint(expected_generation, &material);
  AppendOptionalHash(expected_hash, &material);
  const Hash hunks_hash = Sha256(encoded_hunks);
  material.append(reinterpret_cast<const char*>(hunks_hash.data()),
                  hunks_hash.size());
  AppendOptionalHash(result_hash, &material);
  return Sha256(material);
}

Hash RebaseRequestDigest(const std::string& key,
                         const std::optional<uint64_t>& expected_revision,
                         const std::optional<uint64_t>& expected_epoch,
                         const std::optional<uint64_t>& expected_generation,
                         const std::optional<Hash>& expected_hash,
                         const std::string& reason) {
  std::string material("rebase\0", 7);
  PutBytes32(key, &material);
  AppendOptionalUint(expected_revision, &material);
  AppendOptionalUint(expected_epoch, &material);
  AppendOptionalUint(expected_generation, &material);
  AppendOptionalHash(expected_hash, &material);
  PutBytes32(reason, &material);
  return Sha256(material);
}

Hash DeleteRequestDigest(const std::string& key, uint64_t expected_revision,
                         const std::optional<uint64_t>& expected_epoch,
                         const std::optional<Hash>& expected_hash) {
  std::string material("delete\0", 7);
  PutBytes32(key, &material);
  PutU64(expected_revision, &material);
  AppendOptionalUint(expected_epoch, &material);
  AppendOptionalHash(expected_hash, &material);
  return Sha256(material);
}

enum class ApplyResult { kApplied, kIdempotent, kConflict, kCorruption };

// Private to one FullMerge invocation. This never persists or crosses a DB
// read, document, thread, or generation. The first input is materialized with
// the original byte/hash validation; every subsequent result is produced by
// the unchanged checked Patch/CompoundPatch operation below.
struct ValidatedMergeText {
  bool valid = false;
  StateIdentity source;
  size_t patch_count = 0;
  std::string latest;

  bool Matches(const DocumentState& state) const {
    return valid && source.epoch == state.epoch &&
           source.generation == state.generation &&
           source.revision == state.revision && source.hash == state.latest_hash &&
           patch_count == state.patches.size();
  }

  void Install(const DocumentState& state, std::string value) {
    source.epoch = state.epoch;
    source.generation = state.generation;
    source.revision = state.revision;
    source.hash = state.latest_hash;
    patch_count = state.patches.size();
    latest = std::move(value);
    valid = true;
  }
};

bool MaterializeForApply(const DocumentState& state, std::string* latest,
                         std::string* message, ValidatedMergeText* scratch) {
  if (scratch != nullptr && scratch->Matches(state)) {
    *latest = scratch->latest;
    return true;
  }
  // A missing or mismatched scratch can never bypass the authoritative replay.
  return Materialize(state, latest, message);
}

bool LegacyStateContainsRequestId(const DocumentState& state,
                                  const std::string& request_id) {
  if (state.last_request_id == request_id) return true;
  return std::any_of(
      state.patches.begin(), state.patches.end(),
      [&request_id](const Patch& patch) {
        return patch.request_id == request_id;
      });
}

ApplyResult ApplyPatch(const Patch& patch, DocumentState* state,
                       std::string* message,
                       ValidatedMergeText* scratch = nullptr) {
  if (patch.compound_hunk_index != 0 || patch.compound_hunk_count != 1) {
    *message = "compound Patch metadata requires ApplyCompoundPatches";
    return ApplyResult::kCorruption;
  }
  if (state->deleted) {
    *message = "cannot patch a deleted document";
    return ApplyResult::kConflict;
  }
  for (const Patch& prior : state->patches) {
    if (prior.request_id == patch.request_id) {
      if (SamePatch(prior, patch)) return ApplyResult::kIdempotent;
      *message = "request_id was already used for a different patch";
      return ApplyResult::kConflict;
    }
  }
  if (state->revision != patch.expected_revision) {
    *message = "expected_revision does not match current revision";
    return ApplyResult::kConflict;
  }
  if (patch.expected_epoch.has_value() &&
      state->epoch != *patch.expected_epoch) {
    *message = "expected_epoch does not match current epoch";
    return ApplyResult::kConflict;
  }
  if (patch.expected_generation.has_value() &&
      state->generation != *patch.expected_generation) {
    *message = "expected_generation does not match current generation";
    return ApplyResult::kConflict;
  }
  if (patch.expected_hash.has_value() &&
      state->latest_hash != *patch.expected_hash) {
    *message = "expected_content_sha256 does not match current content";
    return ApplyResult::kConflict;
  }
  std::string latest;
  if (!MaterializeForApply(*state, &latest, message, scratch)) {
    return ApplyResult::kCorruption;
  }
  if (patch.start > patch.end || patch.end > latest.size() ||
      !IsUtf8Boundary(latest, patch.start) ||
      !IsUtf8Boundary(latest, patch.end)) {
    *message = "patch offsets are not valid UTF-8 byte boundaries";
    return ApplyResult::kConflict;
  }
  std::string old = latest.substr(static_cast<size_t>(patch.start),
                                  static_cast<size_t>(patch.end - patch.start));
  if (patch.has_expected_old && old != patch.expected_old) {
    *message = "expected_old_base64 does not match the selected bytes";
    return ApplyResult::kConflict;
  }
  if (patch.kind == PatchKind::kInsert && patch.start != patch.end) {
    *message = "insert patch requires start_byte == end_byte";
    return ApplyResult::kConflict;
  }
  if (patch.kind == PatchKind::kDelete && !patch.replacement.empty()) {
    *message = "delete patch requires an empty replacement";
    return ApplyResult::kConflict;
  }
  latest.replace(static_cast<size_t>(patch.start),
                 static_cast<size_t>(patch.end - patch.start),
                 patch.replacement);
  if (latest.size() > kMaxDocumentBytes || !IsValidUtf8(latest)) {
    *message = "patch result is not a valid bounded UTF-8 document";
    return ApplyResult::kConflict;
  }
  state->patches.push_back(patch);
  ++state->revision;
  state->latest_hash = Sha256(latest);
  state->last_request_id = patch.request_id;
  state->policy_patch_bytes +=
      static_cast<uint64_t>(patch.replacement.size()) + patch.end - patch.start;
  // A policy decision is frozen against an exact source identity.  A later
  // mutation invalidates the old decision; the product may evaluate and arm a
  // fresh intent without losing the accumulated edit-cost observation.
  state->natural_rebase_intent = false;
  state->natural_rebase_source = StateIdentity{};
  if (scratch != nullptr) scratch->Install(*state, std::move(latest));
  return ApplyResult::kApplied;
}

ApplyResult ApplyCompoundPatches(const std::vector<Patch>& patches,
                                 DocumentState* state,
                                 std::string* message,
                                 ValidatedMergeText* scratch = nullptr) {
  std::vector<const Patch*> group;
  if (!CollectCompoundGroup(patches, 0, &group, message) ||
      group.size() != patches.size()) {
    if (message->empty()) *message = "compound request contains trailing hunks";
    return ApplyResult::kCorruption;
  }
  if (patches.size() == 1 && patches.front().compound_hunk_count == 1) {
    return ApplyPatch(patches.front(), state, message, scratch);
  }
  const Patch& first = patches.front();
  if (state->deleted) {
    *message = "cannot patch a deleted document";
    return ApplyResult::kConflict;
  }
  for (size_t index = 0; index < state->patches.size(); ++index) {
    if (state->patches[index].request_id != first.request_id) continue;
    std::vector<const Patch*> prior;
    if (!CollectCompoundGroup(state->patches, index, &prior, message)) {
      return ApplyResult::kCorruption;
    }
    if (prior.size() != patches.size()) {
      *message = "request_id was already used for a different compound patch";
      return ApplyResult::kConflict;
    }
    for (size_t hunk = 0; hunk < patches.size(); ++hunk) {
      if (!SamePatch(*prior[hunk], patches[hunk])) {
        *message = "request_id was already used for a different compound patch";
        return ApplyResult::kConflict;
      }
    }
    return ApplyResult::kIdempotent;
  }
  if (state->revision != first.expected_revision) {
    *message = "expected_revision does not match current revision";
    return ApplyResult::kConflict;
  }
  if (first.expected_epoch.has_value() &&
      state->epoch != *first.expected_epoch) {
    *message = "expected_epoch does not match current epoch";
    return ApplyResult::kConflict;
  }
  if (first.expected_generation.has_value() &&
      state->generation != *first.expected_generation) {
    *message = "expected_generation does not match current generation";
    return ApplyResult::kConflict;
  }
  if (first.expected_hash.has_value() &&
      state->latest_hash != *first.expected_hash) {
    *message = "expected_content_sha256 does not match current content";
    return ApplyResult::kConflict;
  }
  std::string latest;
  if (!MaterializeForApply(*state, &latest, message, scratch)) {
    return ApplyResult::kCorruption;
  }
  std::string next;
  if (!ApplyCompoundToContent(group, latest, &next, message)) {
    return ApplyResult::kConflict;
  }
  state->patches.insert(state->patches.end(), patches.begin(), patches.end());
  ++state->revision;
  state->latest_hash = Sha256(next);
  state->last_request_id = first.request_id;
  for (const Patch& patch : patches) {
    state->policy_patch_bytes +=
        static_cast<uint64_t>(patch.replacement.size()) + patch.end - patch.start;
  }
  state->natural_rebase_intent = false;
  state->natural_rebase_source = StateIdentity{};
  if (scratch != nullptr) scratch->Install(*state, std::move(next));
  return ApplyResult::kApplied;
}

struct TraceState {
  mutable std::mutex mutex;
  std::vector<std::string> events;
  uint64_t jobs_seen = 0;
  uint64_t jobs_seen_lifetime = 0;
  uint64_t candidates = 0;
  uint64_t keeps = 0;
  uint64_t materialized = 0;
  uint64_t published = 0;
  uint64_t published_lifetime = 0;
  uint64_t failed = 0;
  uint64_t db_merge_calls = 0;
  uint64_t dbimpl_read_calls = 0;
  uint64_t dbimpl_write_calls = 0;
  uint64_t cpu_rebases = 0;
  uint64_t projection_bundle_calls = 0;
  uint64_t projection_bundle_state_decodes = 0;
  uint64_t projection_bundle_patch_chain_replays = 0;
  uint64_t projection_bundle_patch_steps = 0;
  uint64_t projection_bundle_decode_ns = 0;
  uint64_t projection_bundle_replay_ns = 0;
  uint64_t projection_bundle_overlay_ns = 0;
  uint64_t projection_ordered_json_builds = 0;
  uint64_t projection_ordered_patch_serializations = 0;
};

struct CompactionSourceIdentity {
  uint64_t epoch = 0;
  uint64_t generation = 0;
  uint64_t revision = 0;
  Hash hash{};
};

struct CompactionCallState {
  CompactionCallState(std::string target_key_arg,
                      CompactionSourceIdentity source_arg)
      : target_key(std::move(target_key_arg)), source(std::move(source_arg)) {}

  void RecordKeep(const char* reason) {
    std::lock_guard<std::mutex> lock(keep_mutex);
    ++keep_reasons[reason == nullptr ? "UNSPECIFIED" : reason];
  }

  std::string target_key;
  CompactionSourceIdentity source;
  std::atomic<uint64_t> jobs_seen{0};
  std::atomic<uint64_t> eligible_jobs{0};
  std::atomic<uint64_t> attempted_chains{0};
  std::atomic<uint64_t> materialized{0};
  std::atomic<uint64_t> published{0};
  std::atomic<uint64_t> failed{0};
  mutable std::mutex keep_mutex;
  std::map<std::string, uint64_t> keep_reasons;
};

struct RuntimeState {
  mutable std::shared_mutex representation_gate;
  // Job Finish holds the exclusive gate. DocumentEngine consumes this set
  // under write_mutex_ then the gate (shared or exclusive). No RocksDB calls
  // from Finish: Install calls it while holding the RocksDB DB mutex.
  std::set<std::string> pending_publications;
  size_t pending_publication_limit = kMaxPendingPublications;
  bool publication_full_scan_required = false;  // sticky for this handle
  std::atomic<uint64_t> pins{0};
  // EC5 diagnostic control.  This is sampled once when a native handle opens
  // and never persisted in RocksDB.  Production/default handles leave it
  // false; the matched-SST runner uses it to keep the exact same armed LSM and
  // CompactionJob pick while suppressing only the semantic rewrite.
  bool test_only_disable_natural_rebase = false;
  mutable std::mutex inference_lease_mutex;
  std::unordered_map<uint64_t, StateIdentity> inference_leases;
  uint64_t next_inference_lease_id = 1;
  // Integrated compaction is an explicitly bounded maintenance window.  The
  // mode mutex makes the enabled bit and optional key one atomic snapshot for
  // CompactionJob::Begin(), while the condition variable lets the caller wait
  // for every job that observed the window before reporting per-call counts.
  mutable std::mutex compaction_mode_mutex;
  std::condition_variable compaction_mode_cv;
  std::shared_ptr<CompactionCallState> integrated_call;
  uint64_t active_integrated_jobs = 0;
  TraceState trace;
};

struct PublicationWork {
  bool full_scan = false;
  size_t scanned_values = 0;
  size_t target_reads = 0;
};

void AddTrace(const std::shared_ptr<RuntimeState>& runtime,
              const std::string& event) {
  std::lock_guard<std::mutex> lock(runtime->trace.mutex);
  if (runtime->trace.events.size() == kMaxTraceEvents) {
    runtime->trace.events.erase(runtime->trace.events.begin());
  }
  runtime->trace.events.push_back(event);
}

class CompactionContextImpl final : public RevKVCompactionContext {
 public:
  CompactionContextImpl(std::shared_ptr<RuntimeState> runtime_arg,
                        RevKVCompactionRequest request_arg, bool eligible,
                        std::shared_ptr<CompactionCallState> call,
                        std::string keep_reason,
                        std::unique_lock<std::shared_mutex>&& gate)
      : runtime(std::move(runtime_arg)),
        request(std::move(request_arg)),
        eligible_(eligible),
        call_(std::move(call)),
        keep_reason_(std::move(keep_reason)),
        gate_(std::move(gate)) {}

  ~CompactionContextImpl() override {
    if (call_ == nullptr) return;
    if (gate_.owns_lock()) gate_.unlock();
    {
      std::lock_guard<std::mutex> lock(runtime->compaction_mode_mutex);
      assert(runtime->active_integrated_jobs != 0);
      --runtime->active_integrated_jobs;
    }
    runtime->compaction_mode_cv.notify_all();
  }

  bool eligible() const override { return eligible_; }
  const char* keep_reason() const override { return keep_reason_.c_str(); }
  const std::shared_ptr<CompactionCallState>& call() const { return call_; }

  void RecordPublication(const Slice& key) const {
    // Subcompaction workers share the context. Finish joins them before
    // consuming this bounded set. Allocation failure cannot mean "no work".
    std::lock_guard<std::mutex> lock(publication_mutex_);
    if (publication_overflow_) return;
    try {
      if (publication_keys_.size() < runtime->pending_publication_limit) {
        publication_keys_.insert(key.ToString());
        return;
      }
    } catch (const std::bad_alloc&) {
    }
    publication_overflow_ = true;
  }

  void RegisterInstalledPublications(bool installed) const {
    if (materialized_count.load(std::memory_order_relaxed) == 0) return;
    assert(gate_.owns_lock());
    // Treat an install error as untrusted rather than assuming its manifest
    // outcome from the status alone. The durable marker remains authoritative.
    if (!installed || publication_overflow_ || publication_keys_.empty()) {
      runtime->publication_full_scan_required = true;
    }
    if (runtime->publication_full_scan_required) return;
    try {
      for (const std::string& key : publication_keys_) {
        if (runtime->pending_publications.size() ==
            runtime->pending_publication_limit) {
          runtime->publication_full_scan_required = true;
          return;
        }
        runtime->pending_publications.insert(key);
      }
    } catch (const std::bad_alloc&) {
      runtime->publication_full_scan_required = true;
    }
  }

  std::shared_ptr<RuntimeState> runtime;
  RevKVCompactionRequest request;
  mutable std::atomic<uint64_t> materialized_count{0};

 private:
  bool eligible_;
  std::shared_ptr<CompactionCallState> call_;
  std::string keep_reason_;
  std::unique_lock<std::shared_mutex> gate_;
  mutable std::mutex publication_mutex_;
  mutable std::set<std::string> publication_keys_;
  mutable bool publication_overflow_ = false;
};

std::string CompactionInputPrefixJson(const RevKVCompactionRequest& request) {
  std::string input_file_numbers = "[";
  for (size_t index = 0; index < request.input_file_numbers.size(); ++index) {
    if (index != 0) input_file_numbers.push_back(',');
    input_file_numbers += std::to_string(request.input_file_numbers[index]);
  }
  input_file_numbers.push_back(']');
  // This is a logical CompactionJob input shape, not a claim about physical
  // device I/O.  File identities, count, aggregate bytes, levels, and key
  // bounds let cost tooling match KEEP/REBASE opportunities without inferring
  // equivalence from a size-only SST snapshot.
  return "\"input_bytes\":" + std::to_string(request.input_bytes) +
         ",\"input_file_numbers\":" + input_file_numbers +
         ",\"input_files\":" + std::to_string(request.input_files) +
         ",\"input_largest_seqno\":" +
         std::to_string(request.input_largest_seqno) +
         ",\"input_level\":" + std::to_string(request.input_level) +
         ",\"input_smallest_seqno\":" +
         std::to_string(request.input_smallest_seqno);
}

class DocumentMergeOperator final : public MergeOperator,
                                    public RevKVCompactionExtension {
 public:
  explicit DocumentMergeOperator(std::shared_ptr<RuntimeState> runtime)
      : runtime_(std::move(runtime)) {}

  const char* Name() const override {
    // This is the backward-decoding family name, not the writer version.
    // A durable format guard fences older writers before they can access a DB
    // containing v3 operands; this operator deliberately keeps decoding v1-3.
    return "RevKVDocumentMergeOperator.v1";
  }

  const RevKVCompactionExtension* GetRevKVCompactionExtension()
      const override {
    return this;
  }

  bool FullMergeV3(const MergeOperationInputV3& merge_in,
                   MergeOperationOutputV3* merge_out) const override {
    return MergeState(merge_in, merge_out, nullptr);
  }

  bool PartialMergeMulti(const Slice&, const std::deque<Slice>& operands,
                         std::string* new_value, Logger*) const override {
    std::vector<Patch> combined;
    bool arm_natural_rebase_after_patches = false;
    for (const Slice& operand : operands) {
      PatchOperand decoded;
      if (!DecodeOperand(operand, &decoded) ||
          combined.size() + decoded.patches.size() > kMaxPatchCount) {
        return false;
      }
      if (!decoded.patches.empty()) {
        // ApplyPatch invalidates an older frozen source.  Only an intent
        // carried by the newest mutating operand can survive partial merge.
        arm_natural_rebase_after_patches =
            decoded.arm_natural_rebase_after_patches;
      } else if (decoded.arm_natural_rebase_after_patches) {
        arm_natural_rebase_after_patches = true;
      }
      combined.insert(combined.end(),
                      std::make_move_iterator(decoded.patches.begin()),
                      std::make_move_iterator(decoded.patches.end()));
    }
    *new_value = EncodeOperand(combined, arm_natural_rebase_after_patches);
    return true;
  }

  std::shared_ptr<RevKVCompactionContext> Begin(
      const RevKVCompactionRequest& request) const override {
    // Keep this lock through the gate decision and context construction.  A
    // Compact() caller can therefore close the window knowing that no job has
    // copied the old authorization without also joining active_integrated_jobs.
    std::unique_lock<std::mutex> mode_lock(runtime_->compaction_mode_mutex);
    const std::shared_ptr<CompactionCallState> call =
        runtime_->integrated_call;
    const bool integrated = call != nullptr;
    if (call != nullptr) {
      call->jobs_seen.fetch_add(1, std::memory_order_relaxed);
    }
    {
      std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
      ++runtime_->trace.jobs_seen;
      ++runtime_->trace.jobs_seen_lifetime;
    }
    std::string reason;
    if (!request.no_snapshots) {
      reason = "SNAPSHOT_PRESENT";
    } else if (runtime_->pins.load(std::memory_order_acquire) != 0) {
      reason = "PIN_PRESENT";
    } else if (request.manual && !integrated) {
      // A physical CompactRange() is an SST maintenance request, not a
      // semantic publication authorization.  In particular, it must not
      // consume a natural-rebase intent that an earlier patch armed for an
      // ordinary background CompactionJob.
      reason = "MANUAL_PHYSICAL_ONLY";
    }
    std::unique_lock<std::shared_mutex> gate(runtime_->representation_gate,
                                             std::defer_lock);
    if (reason.empty() && !gate.try_lock()) reason = "EXCLUSIVE_GATE_BUSY";
    bool eligible = reason.empty();
    if (call != nullptr) {
      if (eligible) {
        call->eligible_jobs.fetch_add(1, std::memory_order_relaxed);
      } else {
        call->RecordKeep(reason.c_str());
      }
    }
    const std::string input_trace = CompactionInputPrefixJson(request);
    if (!eligible) {
      AddTrace(runtime_,
               "{\"event\":\"KEEP_JOB\"," + input_trace +
                   ",\"job_id\":" +
                   std::to_string(request.job_id) +
                   ",\"largest_user_key_base64\":" +
                   JsonEscape(Base64Encode(request.largest_user_key)) +
                   ",\"manual\":" +
                   std::string(request.manual ? "true" : "false") +
                   ",\"mode\":" +
                   JsonEscape(integrated ? "POLICY_WINDOW" : "NATURAL") +
                   ",\"output_level\":" +
                   std::to_string(request.output_level) +
                   ",\"reason\":" + JsonEscape(reason) +
                   ",\"smallest_user_key_base64\":" +
                   JsonEscape(Base64Encode(request.smallest_user_key)) + "}");
    } else {
      AddTrace(runtime_,
               "{\"event\":\"CANDIDATE_JOB\"," + input_trace +
                   ",\"job_id\":" +
                   std::to_string(request.job_id) +
                   ",\"largest_user_key_base64\":" +
                   JsonEscape(Base64Encode(request.largest_user_key)) +
                   ",\"manual\":" +
                   std::string(request.manual ? "true" : "false") +
                   ",\"mode\":" +
                   JsonEscape(integrated ? "POLICY_WINDOW" : "NATURAL") +
                   ",\"output_level\":" +
                   std::to_string(request.output_level) +
                   ",\"smallest_user_key_base64\":" +
                   JsonEscape(Base64Encode(request.smallest_user_key)) + "}");
    }
    auto context = std::make_shared<CompactionContextImpl>(
        runtime_, request, eligible, call, reason,
        std::move(gate));
    if (integrated) ++runtime_->active_integrated_jobs;
    return context;
  }

  bool FullMergeForCompaction(
      const RevKVCompactionContext& context,
      const MergeOperationInputV3& merge_in,
      MergeOperationOutputV3* merge_out) const override {
    auto& concrete = static_cast<const CompactionContextImpl&>(context);
    if (!concrete.eligible()) return FullMergeV3(merge_in, merge_out);
    const std::shared_ptr<CompactionCallState>& call = concrete.call();
    if (call != nullptr &&
        merge_in.key.compare(Slice(call->target_key)) != 0) {
      bool merged = MergeState(merge_in, merge_out, nullptr);
      if (merged) Keep(context, merge_in.key, "OUTSIDE_TARGET_KEY");
      return merged;
    }
    if (call != nullptr) {
      call->attempted_chains.fetch_add(1, std::memory_order_relaxed);
    }
    DocumentState merged;
    if (!MergeState(merge_in, merge_out, &merged)) return false;
    if (runtime_->test_only_disable_natural_rebase &&
        merged.natural_rebase_intent) {
      Keep(context, merge_in.key, "TEST_ONLY_SEMANTIC_REBASE_DISABLED");
      return true;
    }
    if (!merged.natural_rebase_intent) {
      Keep(context, merge_in.key, "POLICY_KEEP");
      return true;
    }
    const StateIdentity& frozen = merged.natural_rebase_source;
    if (merged.epoch != frozen.epoch ||
        merged.generation != frozen.generation ||
        merged.revision != frozen.revision ||
        merged.latest_hash != frozen.hash) {
      Keep(context, merge_in.key, "SOURCE_IDENTITY_MISMATCH");
      return true;
    }
    if (call != nullptr &&
        (frozen.epoch != call->source.epoch ||
         frozen.generation != call->source.generation ||
         frozen.revision != call->source.revision ||
         frozen.hash != call->source.hash)) {
      Keep(context, merge_in.key, "POLICY_WINDOW_SOURCE_MISMATCH");
      return true;
    }
    if (merged.rebase_publication_pending) {
      Keep(context, merge_in.key, "PUBLICATION_RECOVERY_PENDING");
      return true;
    }
    if (merged.deleted) {
      Keep(context, merge_in.key, "DELETED_STATE");
      return true;
    }
    if (merged.patches.empty()) {
      Keep(context, merge_in.key, "NO_PATCH_HISTORY");
      return true;
    }
    std::string latest;
    std::string error;
    if (!Materialize(merged, &latest, &error)) return false;
    uint64_t source_generation = merged.generation;
    uint64_t source_revision = merged.revision;
    merged.rebase_publication_source = frozen;
    merged.rebase_publication_pending = true;
    merged.natural_rebase_intent = false;
    merged.natural_rebase_source = StateIdentity{};
    merged.policy_patch_bytes = 0;
    merged.base = std::move(latest);
    merged.base_revision = merged.revision;
    ++merged.generation;
    merged.patches.clear();
    merge_out->new_value = EncodeState(merged);
    concrete.RecordPublication(merge_in.key);
    concrete.materialized_count.fetch_add(1, std::memory_order_relaxed);
    if (call != nullptr) {
      call->materialized.fetch_add(1, std::memory_order_relaxed);
    }
    {
      std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
      ++runtime_->trace.candidates;
      ++runtime_->trace.materialized;
    }
    AddTrace(runtime_,
             "{\"event\":\"MATERIALIZED\",\"job_id\":" +
                 std::to_string(concrete.request.job_id) + ",\"key_base64\":" +
                 JsonEscape(Base64Encode(merge_in.key.ToString())) +
                 ",\"new_generation\":" +
                 std::to_string(merged.generation) + ",\"revision\":" +
                 std::to_string(source_revision) +
                 ",\"source_generation\":" +
                 std::to_string(source_generation) + "}");
    return true;
  }

  void Keep(const RevKVCompactionContext& context, const Slice& key,
            const char* reason) const override {
    const auto& concrete = static_cast<const CompactionContextImpl&>(context);
    if (concrete.call() != nullptr) {
      concrete.call()->RecordKeep(reason);
    }
    {
      std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
      ++runtime_->trace.keeps;
    }
    AddTrace(runtime_,
             "{\"event\":\"KEEP\",\"job_id\":" +
                 std::to_string(concrete.request.job_id) + ",\"key_base64\":" +
                 JsonEscape(Base64Encode(key.ToString())) + ",\"reason\":" +
                 JsonEscape(reason == nullptr ? "UNSPECIFIED" : reason) + "}");
  }

  void Finish(const RevKVCompactionContext& context, bool installed,
              uint64_t output_files, uint64_t output_bytes,
              const std::vector<uint64_t>& output_file_numbers) const override {
    const auto& concrete = static_cast<const CompactionContextImpl&>(context);
    concrete.RegisterInstalledPublications(installed);
    uint64_t count =
        concrete.materialized_count.load(std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
      if (installed) {
        runtime_->trace.published += count;
        runtime_->trace.published_lifetime += count;
        if (count == 0) ++runtime_->trace.keeps;
      } else {
        runtime_->trace.failed += count;
      }
    }
    if (concrete.call() != nullptr) {
      if (installed) {
        concrete.call()->published.fetch_add(count,
                                             std::memory_order_relaxed);
      } else {
        concrete.call()->failed.fetch_add(count, std::memory_order_relaxed);
      }
      if (installed && count == 0) {
        concrete.call()->RecordKeep("NO_ELIGIBLE_CHAIN");
      }
    }
    if (installed && count == 0) {
      AddTrace(runtime_,
               "{\"event\":\"KEEP\",\"job_id\":" +
                   std::to_string(concrete.request.job_id) +
                   ",\"key_base64\":\"\",\"reason\":\"NO_ELIGIBLE_CHAIN\"}");
    }
    const char* finish_event =
        !installed ? "JOB_FAILED"
                   : count == 0 ? "JOB_INSTALLED_NO_REBASE" : "PUBLISHED";
    std::string output_numbers = "[";
    for (size_t index = 0; index < output_file_numbers.size(); ++index) {
      if (index != 0) output_numbers.push_back(',');
      output_numbers += std::to_string(output_file_numbers[index]);
    }
    output_numbers.push_back(']');
    AddTrace(runtime_,
             "{\"event\":" + JsonEscape(finish_event) + "," +
                 CompactionInputPrefixJson(concrete.request) +
                 ",\"job_id\":" + std::to_string(concrete.request.job_id) +
                 ",\"largest_user_key_base64\":" +
                 JsonEscape(Base64Encode(concrete.request.largest_user_key)) +
                 ",\"manual\":" +
                 std::string(concrete.request.manual ? "true" : "false") +
                 ",\"materialized\":" + std::to_string(count) +
                 ",\"mode\":" +
                 JsonEscape(concrete.call() != nullptr ? "POLICY_WINDOW"
                                                       : "NATURAL") +
                 ",\"output_bytes\":" + std::to_string(output_bytes) +
                 ",\"output_file_numbers\":" + output_numbers +
                 ",\"output_files\":" + std::to_string(output_files) +
                 ",\"output_level\":" +
                 std::to_string(concrete.request.output_level) +
                 ",\"smallest_user_key_base64\":" +
                 JsonEscape(Base64Encode(concrete.request.smallest_user_key)) +
                 "}");
  }

 private:
  bool MergeState(const MergeOperationInputV3& merge_in,
                  MergeOperationOutputV3* merge_out,
                  DocumentState* decoded_result) const {
    const Slice* base = std::get_if<Slice>(&merge_in.existing_value);
    if (base == nullptr) {
      merge_out->op_failure_scope = OpFailureScope::kMustMerge;
      return false;
    }
    DocumentState state;
    if (!DecodeState(*base, &state)) {
      merge_out->op_failure_scope = OpFailureScope::kMustMerge;
      return false;
    }
    ValidatedMergeText scratch;
    for (const Slice& operand : merge_in.operand_list) {
      PatchOperand decoded;
      if (!DecodeOperand(operand, &decoded)) {
        merge_out->op_failure_scope = OpFailureScope::kMustMerge;
        return false;
      }
      size_t patch_index = 0;
      while (patch_index < decoded.patches.size()) {
        std::vector<const Patch*> group;
        std::string message;
        if (!CollectCompoundGroup(decoded.patches, patch_index, &group,
                                  &message)) {
          merge_out->op_failure_scope = OpFailureScope::kMustMerge;
          return false;
        }
        std::vector<Patch> owned_group;
        owned_group.reserve(group.size());
        for (const Patch* patch : group) owned_group.push_back(*patch);
        ApplyResult result =
            ApplyCompoundPatches(owned_group, &state, &message, &scratch);
        if (result == ApplyResult::kConflict ||
            result == ApplyResult::kCorruption) {
          merge_out->op_failure_scope = OpFailureScope::kMustMerge;
          return false;
        }
        patch_index += group.size();
      }
      if (decoded.arm_natural_rebase_after_patches) {
        state.natural_rebase_intent = true;
        state.natural_rebase_source.epoch = state.epoch;
        state.natural_rebase_source.generation = state.generation;
        state.natural_rebase_source.revision = state.revision;
        state.natural_rebase_source.hash = state.latest_hash;
      }
    }
    merge_out->new_value = EncodeState(state);
    if (decoded_result != nullptr) *decoded_result = std::move(state);
    return true;
  }

  std::shared_ptr<RuntimeState> runtime_;
};

NativeResult StatusError(const Status& status, const char* operation) {
  int native_status = REVKV_NATIVE_IO_ERROR;
  const char* code = "ROCKSDB_IO_ERROR";
  if (status.IsNotFound()) {
    native_status = REVKV_NATIVE_NOT_FOUND;
    code = "DOCUMENT_NOT_FOUND";
  } else if (status.IsCorruption()) {
    native_status = REVKV_NATIVE_CORRUPTION;
    code = "ROCKSDB_CORRUPTION";
  } else if (status.IsBusy() || status.IsTryAgain() || status.IsTimedOut()) {
    native_status = REVKV_NATIVE_BUSY;
    code = "ROCKSDB_BUSY";
  } else if (status.IsInvalidArgument()) {
    native_status = REVKV_NATIVE_INVALID_ARGUMENT;
    code = "ROCKSDB_INVALID_ARGUMENT";
  } else if (status.IsNotSupported()) {
    native_status = REVKV_NATIVE_UNSUPPORTED;
    code = "ROCKSDB_UNSUPPORTED";
  }
  return Error(native_status, code, std::string(operation) + " failed",
               "{\"rocksdb_status\":" + JsonEscape(status.ToString()) + "}");
}

NativeResult ParseRequest(const uint8_t* data, size_t len,
                          const char* expected_operation, JsonObject* request) {
  NativeResult parsed = JsonObject::Parse(data, len, request);
  if (parsed.status != REVKV_NATIVE_OK) return parsed;
  std::string schema;
  parsed = request->RequireString("schema", &schema);
  if (parsed.status != REVKV_NATIVE_OK) return parsed;
  if (schema != "revkv.native.request.v1") {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "SCHEMA_MISMATCH",
                 "request schema is not supported");
  }
  std::string operation;
  parsed = request->RequireString("operation", &operation);
  if (parsed.status != REVKV_NATIVE_OK) return parsed;
  if (operation != expected_operation) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "OPERATION_MISMATCH",
                 "request operation does not match the ABI function");
  }
  return Ok("{}");
}

NativeResult RequireIdentity(const JsonObject& request, std::string* tenant,
                             std::string* document) {
  NativeResult result = request.RequireString("tenant_id", tenant);
  if (result.status != REVKV_NATIVE_OK) return result;
  result = request.RequireString("doc_id", document);
  if (result.status != REVKV_NATIVE_OK) return result;
  if (tenant->empty() || document->empty()) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_IDENTITY",
                 "tenant_id and doc_id must be non-empty");
  }
  if (tenant->size() > std::numeric_limits<uint32_t>::max() ||
      document->size() > std::numeric_limits<uint32_t>::max()) {
    return Error(REVKV_NATIVE_INVALID_ARGUMENT, "IDENTITY_TOO_LARGE",
                 "tenant_id or doc_id exceeds the native limit");
  }
  return Ok("{}");
}

bool BoundedJsonObject(const std::string& value) {
  return !value.empty() && value.size() <= kMaxLedgerRecordBytes &&
         value.front() == '{' && value.back() == '}' && IsValidUtf8(value);
}

bool DecodeSequence(const std::string& encoded, uint64_t* value) {
  if (encoded.empty() || (encoded.size() > 1 && encoded.front() == '0')) {
    return false;
  }
  uint64_t parsed = 0;
  for (const char character : encoded) {
    if (character < '0' || character > '9') return false;
    const uint64_t digit = static_cast<uint64_t>(character - '0');
    if (parsed > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
      return false;
    }
    parsed = parsed * 10 + digit;
  }
  *value = parsed;
  return true;
}

// Derived, rebuildable index. R: and O: remain the only lifecycle authority.
constexpr char kOwnerIndexPrefix[] = "IX1:";
constexpr char kOwnerIndexQualified[] = "IX1:Q";
constexpr size_t kOwnerIndexBuildBytes = 32ULL * 1024 * 1024;
constexpr size_t kOwnerIndexBuildRows = 100000;

struct OwnerIndexIdentity {
  std::string scope;
  std::string generation_scope;
  std::string id;
  uint64_t incarnation = 1;
  std::string value() const {
    std::string result;
    PutU64(incarnation, &result);
    result += id;
    return result;
  }
  std::string entry() const { return "IX1:A:" + scope + ":" + id; }
  std::string high() const { return "IX1:H:" + scope; }
  std::string generation_entry() const { return "IX1:G:" + generation_scope + ":" + id; }
};

bool OwnerGenerationScope(const JsonObject& fields, std::string* scope) {
  std::string encoded;
  for (const char* name : {"tenant_id", "doc_id"}) {
    std::string value;
    if (fields.RequireString(name, &value).status != REVKV_NATIVE_OK ||
        value.empty() || value.find('\0') != std::string::npos) return false;
    PutBytes32(value, &encoded);
  }
  for (const char* name : {"epoch", "generation"}) {
    uint64_t value;
    if (fields.RequireUint(name, &value).status != REVKV_NATIVE_OK || !value) return false;
    PutU64(value, &encoded);
  }
  *scope = HashHex(Sha256(encoded));
  return true;
}

bool OwnerIndexOutbox(const std::string& id, const std::string& record, bool* released) {
  JsonObject fields;
  std::string embedded, schema, state;
  if (JsonObject::ParseRecord(record, &fields).status != REVKV_NATIVE_OK ||
      fields.RequireString("outbox_id", &embedded).status != REVKV_NATIVE_OK || embedded != id)
    return false;
  // Unknown schemas/states must remain visible to the existing safe recovery.
  *released = fields.RequireString("schema", &schema).status == REVKV_NATIVE_OK &&
      schema == "revkv.native.owner-outbox.v2" &&
      fields.RequireString("state", &state).status == REVKV_NATIVE_OK && state == "RELEASED";
  return true;
}

bool OwnerIndexScope(const JsonObject& fields, std::string* scope) {
  std::string encoded;
  for (const char* name : {"tenant_id", "doc_id", "representation",
                           "artifact_identity", "compute_signature"}) {
    std::string value;
    if (fields.RequireString(name, &value).status != REVKV_NATIVE_OK ||
        value.empty() || value.find('\0') != std::string::npos) return false;
    PutBytes32(value, &encoded);
  }
  for (const char* name : {"epoch", "generation"}) {
    uint64_t value;
    if (fields.RequireUint(name, &value).status != REVKV_NATIVE_OK || value == 0)
      return false;
    PutU64(value, &encoded);
  }
  *scope = HashHex(Sha256(encoded));
  return true;
}

bool OwnerIndexRecord(const std::string& id, const std::string& record,
                      OwnerIndexIdentity* identity) {
  JsonObject fields, owner;
  if (JsonObject::ParseRecord(record, &fields).status != REVKV_NATIVE_OK ||
      fields.RequireObject("owner", &owner).status != REVKV_NATIVE_OK) return false;
  std::string embedded_id, tenant, document, representation, artifact, signature;
  uint64_t epoch, generation;
  std::optional<uint64_t> incarnation;
  if (fields.RequireString("record_id", &embedded_id).status != REVKV_NATIVE_OK ||
      embedded_id != id || id.empty() || id.size() > 256 ||
      fields.RequireString("tenant_id", &tenant).status != REVKV_NATIVE_OK ||
      fields.RequireString("doc_id", &document).status != REVKV_NATIVE_OK ||
      fields.RequireString("representation", &representation).status != REVKV_NATIVE_OK ||
      owner.RequireString("key", &artifact).status != REVKV_NATIVE_OK ||
      owner.RequireString("compute_signature", &signature).status != REVKV_NATIVE_OK ||
      owner.RequireUint("epoch", &epoch).status != REVKV_NATIVE_OK ||
      owner.RequireUint("generation", &generation).status != REVKV_NATIVE_OK ||
      owner.OptionalUint("cache_incarnation", &incarnation).status != REVKV_NATIVE_OK ||
      (incarnation.has_value() && *incarnation == 0)) return false;
  const std::string descriptor =
      "{\"tenant_id\":" + JsonEscape(tenant) + ",\"doc_id\":" + JsonEscape(document) +
      ",\"representation\":" + JsonEscape(representation) +
      ",\"artifact_identity\":" + JsonEscape(artifact) +
      ",\"compute_signature\":" + JsonEscape(signature) +
      ",\"epoch\":" + std::to_string(epoch) +
      ",\"generation\":" + std::to_string(generation) + "}";
  JsonObject scope_fields;
  if (JsonObject::ParseRecord(descriptor, &scope_fields).status != REVKV_NATIVE_OK ||
      !OwnerIndexScope(scope_fields, &identity->scope) ||
      !OwnerGenerationScope(scope_fields, &identity->generation_scope)) return false;
  identity->id = id;
  identity->incarnation = incarnation.value_or(1);
  return true;
}

std::string DocumentKey(const std::string& tenant,
                        const std::string& document) {
  std::string key("RVK1", 4);
  PutU32(static_cast<uint32_t>(tenant.size()), &key);
  key.append(tenant);
  PutU32(static_cast<uint32_t>(document.size()), &key);
  key.append(document);
  return key;
}

bool DecodeDocumentKey(const Slice& encoded, std::string* tenant,
                       std::string* document) {
  BinaryReader reader(encoded);
  std::string magic;
  uint32_t tenant_size = 0;
  uint32_t document_size = 0;
  return reader.Bytes(4, &magic) && magic == "RVK1" &&
         reader.U32(&tenant_size) && reader.Bytes(tenant_size, tenant) &&
         reader.U32(&document_size) &&
         reader.Bytes(document_size, document) && reader.Done();
}

std::string PatchKindName(PatchKind kind) {
  switch (kind) {
    case PatchKind::kInsert:
      return "insert";
    case PatchKind::kDelete:
      return "delete";
    case PatchKind::kReplace:
      return "replace";
  }
  return "unknown";
}

std::string MutationJson(const char* operation, const std::string& tenant,
                         const std::string& document,
                         const DocumentState& state, bool idempotent) {
  return "{\"doc_id\":" + JsonEscape(document) +
         ",\"document_epoch\":" + std::to_string(state.epoch) +
         ",\"generation\":" + std::to_string(state.generation) +
         ",\"idempotent_replay\":" +
         std::string(idempotent ? "true" : "false") +
         ",\"operation\":" + JsonEscape(operation) +
         ",\"revision\":" + std::to_string(state.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(state.latest_hash)) +
         ",\"tenant_id\":" + JsonEscape(tenant) + "}";
}

std::string LatestJson(const std::string& tenant,
                       const std::string& document,
                       const DocumentState& state,
                       const std::string& latest) {
  return "{\"content_base64\":" + JsonEscape(Base64Encode(latest)) +
         ",\"doc_id\":" + JsonEscape(document) +
         ",\"document_epoch\":" + std::to_string(state.epoch) +
         ",\"generation\":" + std::to_string(state.generation) +
         ",\"representation_version\":" +
         std::to_string(kRepresentationVersion) +
         ",\"revision\":" + std::to_string(state.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(state.latest_hash)) +
         ",\"size_bytes\":" + std::to_string(latest.size()) +
         ",\"tenant_id\":" + JsonEscape(tenant) + "}";
}

std::string PolicyMetadataJson(const std::string& tenant,
                               const std::string& document,
                               const DocumentState& state) {
  uint64_t hunk_count = 0;
  uint64_t logical_revision_count = 0;
  uint64_t previous_revision = 0;
  for (const Patch& patch : state.patches) {
    ++hunk_count;
    const uint64_t revision = patch.expected_revision + 1;
    if (revision != previous_revision) {
      ++logical_revision_count;
      previous_revision = revision;
    }
  }
  return "{\"base_revision\":" + std::to_string(state.base_revision) +
         ",\"doc_id\":" + JsonEscape(document) +
         ",\"document_epoch\":" + std::to_string(state.epoch) +
         ",\"generation\":" + std::to_string(state.generation) +
         ",\"hunk_count\":" + std::to_string(hunk_count) +
         ",\"logical_revision_count\":" + std::to_string(logical_revision_count) +
         ",\"revision\":" + std::to_string(state.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(state.latest_hash)) +
         ",\"tenant_id\":" + JsonEscape(tenant) + "}";
}

std::string InferenceJson(const std::string& tenant,
                          const std::string& document,
                          const DocumentState& state,
                          const ReadProjection& projection) {
  const auto identity_json = [](const StateIdentity& identity) {
    return "{\"document_epoch\":" + std::to_string(identity.epoch) +
           ",\"generation\":" + std::to_string(identity.generation) +
           ",\"revision\":" + std::to_string(identity.revision) +
           ",\"sha256\":" + JsonEscape(HashHex(identity.hash)) + "}";
  };
  const std::string natural_source =
      state.natural_rebase_intent
          ? identity_json(state.natural_rebase_source)
          : "null";
  const std::string publication_source =
      state.rebase_publication_pending
          ? identity_json(state.rebase_publication_source)
          : "null";
  return "{\"base_content_base64\":" + JsonEscape(Base64Encode(state.base)) +
         ",\"base_revision\":" + std::to_string(state.base_revision) +
         ",\"doc_id\":" + JsonEscape(document) +
         ",\"document_epoch\":" + std::to_string(state.epoch) +
         ",\"generation\":" + std::to_string(state.generation) +
         ",\"history_metrics\":{\"compound_revision_count\":" +
         std::to_string(projection.compound_revision_count) +
         ",\"history_removed_bytes\":" +
         std::to_string(projection.history_removed_bytes) +
         ",\"history_replacement_bytes\":" +
         std::to_string(projection.history_replacement_bytes) +
         ",\"hunk_count\":" + std::to_string(projection.hunk_count) +
         ",\"logical_revision_count\":" +
         std::to_string(projection.logical_revision_count) + "}" +
         ",\"maintenance\":{\"natural_rebase_intent\":" +
         std::string(state.natural_rebase_intent ? "true" : "false") +
         ",\"natural_source\":" + natural_source +
         ",\"policy_patch_bytes\":" +
         std::to_string(state.policy_patch_bytes) +
         ",\"publication_source\":" + publication_source +
         ",\"rebase_publication_pending\":" +
         std::string(state.rebase_publication_pending ? "true" : "false") +
         "}" +
         ",\"ordered_patches\":" + projection.ordered_patches_json +
         ",\"representation_version\":" +
         std::to_string(kRepresentationVersion) +
         ",\"revision\":" + std::to_string(state.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(state.latest_hash)) +
         ",\"tenant_id\":" + JsonEscape(tenant) + "}";
}

std::string ProjectionBlockMapJson(const DocumentState& state,
                                   const ReadProjection& projection) {
  std::string blocks = "[";
  for (size_t i = 0; i < projection.blocks.size(); ++i) {
    if (i != 0) blocks.push_back(',');
    const ProjectionBlock& block = projection.blocks[i];
    const Hash base_hash = Sha256(state.base.substr(
        block.base_start, block.base_end - block.base_start));
    blocks += "{\"affected\":";
    blocks += projection.overlay_supported
                  ? (block.affected ? "true" : "false")
                  : "null";
    blocks += ",\"base_end_byte\":" + std::to_string(block.base_end) +
              ",\"base_sha256\":" + JsonEscape(HashHex(base_hash)) +
              ",\"base_start_byte\":" +
              std::to_string(block.base_start) + ",\"block_id\":" +
              JsonEscape(block.block_id) + ",\"current_end_byte\":";
    blocks += projection.overlay_supported
                  ? std::to_string(block.current_end)
                  : "null";
    blocks += ",\"current_start_byte\":";
    blocks += projection.overlay_supported
                  ? std::to_string(block.current_start)
                  : "null";
    blocks += ",\"ordinal\":" + std::to_string(block.ordinal) + "}";
  }
  blocks.push_back(']');
  return blocks;
}

std::string LatestBlocksJson(const DocumentState& state,
                             const ReadProjection& projection) {
  std::string affected = "[";
  if (projection.overlay_supported) {
    bool first = true;
    for (const ProjectionBlock& block : projection.blocks) {
      if (!block.affected) continue;
      if (!first) affected.push_back(',');
      first = false;
      const std::string content = projection.latest.substr(
          block.current_start, block.current_end - block.current_start);
      affected +=
          "{\"base_end_byte\":" + std::to_string(block.base_end) +
          ",\"base_start_byte\":" + std::to_string(block.base_start) +
          ",\"block_id\":" + JsonEscape(block.block_id) +
          ",\"content_base64\":" + JsonEscape(Base64Encode(content)) +
          ",\"current_end_byte\":" +
          std::to_string(block.current_end) +
          ",\"current_start_byte\":" +
          std::to_string(block.current_start) +
          ",\"latest_revision\":" +
          std::to_string(block.latest_revision) + ",\"ordinal\":" +
          std::to_string(block.ordinal) + ",\"tombstone\":" +
          std::string(content.empty() ? "true" : "false") + "}";
    }
  }
  affected.push_back(']');
  std::string fallback = "null";
  std::string oracle =
      "{\"reconstructed_sha256\":" +
      (projection.overlay_supported
           ? JsonEscape(HashHex(Sha256(projection.latest)))
           : "null") +
      ",\"verified\":" +
      std::string(projection.overlay_supported ? "true" : "false") + "}";
  if (!projection.overlay_supported) {
    fallback =
        "{\"content_base64\":" +
        JsonEscape(Base64Encode(projection.latest)) + ",\"reason\":" +
        JsonEscape(projection.unsupported_reason) + ",\"reason_code\":" +
        JsonEscape(projection.unsupported_reason_code) +
        ",\"representation_kind\":\"FULL_LATEST\"" +
        ",\"unsupported_patch_index\":" +
        std::to_string(projection.unsupported_patch_index) + "}";
  }
  return "{\"affected_blocks\":" + affected + ",\"block_map\":" +
         ProjectionBlockMapJson(state, projection) +
         ",\"fallback\":" + fallback + ",\"map_complete\":" +
         std::string(projection.overlay_supported ? "true" : "false") +
         ",\"oracle\":" + oracle +
         ",\"renderer_version\":\"rockskv.latest-blocks.v1\"" +
         ",\"representation_kind\":\"LATEST_BLOCKS\"" +
         ",\"status\":" +
         JsonEscape(projection.overlay_supported ? "SUPPORTED"
                                                 : "UNSUPPORTED") +
         "}";
}

struct FoldedUpdate {
  size_t base_start = 0;
  size_t base_end = 0;
  std::string expected_base;
  std::string current;
  std::string context_before;
  std::string context_after;
  uint64_t effective_revision = 0;
  uint64_t overwrite_depth = 0;
  bool anchor_unique = false;
  bool location_context_expanded = false;
  std::string granularity;
  std::string block_id;
};

struct FoldedDiagnostics {
  uint64_t effective_expected_base_bytes = 0;
  uint64_t effective_current_bytes = 0;
  uint64_t anchor_bytes = 0;
  uint64_t location_context_expansion_count = 0;
  uint64_t unresolved_anchor_count = 0;
  uint64_t max_overwrite_depth = 0;
  bool whole_base_range = false;
  std::string failure_code;
  std::string failure_reason;
};

struct FoldPiece {
  bool from_base = false;
  size_t base_start = 0;
  size_t base_end = 0;
  std::string current;
  uint64_t latest_revision = 0;
  uint64_t overwrite_depth = 0;

  size_t size() const {
    return from_base ? base_end - base_start : current.size();
  }
};

size_t Utf8Floor(const std::string& value, size_t offset) {
  offset = std::min(offset, value.size());
  while (offset != 0 && !IsUtf8Boundary(value, offset)) --offset;
  return offset;
}

size_t Utf8Ceil(const std::string& value, size_t offset) {
  offset = std::min(offset, value.size());
  while (offset < value.size() && !IsUtf8Boundary(value, offset)) ++offset;
  return offset;
}

void CommonUtf8Edges(const std::string& base, const std::string& current,
                     size_t* prefix, size_t* suffix) {
  const size_t shared = std::min(base.size(), current.size());
  *prefix = 0;
  while (*prefix < shared && base[*prefix] == current[*prefix]) ++*prefix;
  *prefix = Utf8Floor(base, *prefix);
  *suffix = 0;
  while (*suffix < base.size() - *prefix &&
         *suffix < current.size() - *prefix &&
         base[base.size() - *suffix - 1] ==
             current[current.size() - *suffix - 1]) {
    ++*suffix;
  }
  while (*suffix != 0 &&
         (!IsUtf8Boundary(base, base.size() - *suffix) ||
          !IsUtf8Boundary(current, current.size() - *suffix))) {
    --*suffix;
  }
}

size_t SplitFoldPiecesAt(std::vector<FoldPiece>* pieces, size_t offset) {
  size_t cursor = 0;
  for (size_t index = 0; index < pieces->size(); ++index) {
    FoldPiece& piece = (*pieces)[index];
    const size_t end = cursor + piece.size();
    if (offset == cursor) return index;
    if (offset == end) return index + 1;
    if (offset < end) {
      const size_t local = offset - cursor;
      FoldPiece right = piece;
      if (piece.from_base) {
        right.base_start = piece.base_start + local;
        piece.base_end = right.base_start;
      } else {
        right.current = piece.current.substr(local);
        piece.current.resize(local);
      }
      pieces->insert(pieces->begin() + static_cast<std::ptrdiff_t>(index + 1),
                     std::move(right));
      return index + 1;
    }
    cursor = end;
  }
  return offset == cursor ? pieces->size() : std::numeric_limits<size_t>::max();
}

bool ApplyPatchToFoldPieces(const Patch& patch,
                            std::vector<FoldPiece>* pieces) {
  const size_t begin = SplitFoldPiecesAt(pieces, patch.start);
  const size_t end = SplitFoldPiecesAt(pieces, patch.end);
  if (begin == std::numeric_limits<size_t>::max() ||
      end == std::numeric_limits<size_t>::max() || begin > end) {
    return false;
  }
  uint64_t overwrite_depth = 0;
  for (size_t index = begin; index < end; ++index) {
    overwrite_depth =
        std::max(overwrite_depth, (*pieces)[index].overwrite_depth);
  }
  pieces->erase(pieces->begin() + static_cast<std::ptrdiff_t>(begin),
                pieces->begin() + static_cast<std::ptrdiff_t>(end));
  if (!patch.replacement.empty()) {
    FoldPiece replacement;
    replacement.current = patch.replacement;
    replacement.latest_revision = patch.expected_revision + 1;
    replacement.overwrite_depth = overwrite_depth + 1;
    pieces->insert(pieces->begin() + static_cast<std::ptrdiff_t>(begin),
                   std::move(replacement));
  }
  return true;
}

std::string MaterializeFoldPieces(const std::string& base,
                                  const std::vector<FoldPiece>& pieces) {
  std::string current;
  for (const FoldPiece& piece : pieces) {
    if (piece.from_base) {
      current.append(base, piece.base_start, piece.base_end - piece.base_start);
    } else {
      current.append(piece.current);
    }
  }
  return current;
}

bool OccursExactlyOnce(const std::string& haystack,
                       const std::string& needle) {
  if (needle.empty()) return false;
  const size_t first = haystack.find(needle);
  return first != std::string::npos &&
         haystack.find(needle, first + 1) == std::string::npos;
}

bool AttachFoldedLocationContext(const std::string& base,
                                 FoldedUpdate* update) {
  constexpr size_t kInitialContext = 48;
  constexpr size_t kMaximumContext = 512;
  for (size_t context = kInitialContext; context <= kMaximumContext;
       context += 32) {
    const size_t before_start = Utf8Ceil(
        base, update->base_start > context ? update->base_start - context : 0);
    const size_t after_end = Utf8Floor(
        base, std::min(base.size(), update->base_end + context));
    const std::string location =
        base.substr(before_start, after_end - before_start);
    if (!OccursExactlyOnce(base, location)) continue;
    update->context_before =
        base.substr(before_start, update->base_start - before_start);
    update->context_after =
        base.substr(update->base_end, after_end - update->base_end);
    update->anchor_unique = true;
    update->location_context_expanded = context > kInitialContext;
    return true;
  }
  return false;
}

bool AppendMinimalFoldedUpdate(const DocumentState& state, size_t base_start,
                               size_t base_end, std::string current,
                               uint64_t effective_revision,
                               uint64_t overwrite_depth,
                               std::vector<FoldedUpdate>* updates,
                               FoldedDiagnostics* diagnostics) {
  std::string expected = state.base.substr(base_start, base_end - base_start);
  size_t prefix = 0;
  size_t suffix = 0;
  CommonUtf8Edges(expected, current, &prefix, &suffix);
  const size_t expected_changed = expected.size() - prefix - suffix;
  const size_t current_changed = current.size() - prefix - suffix;
  if (expected_changed == 0 && current_changed == 0) return true;

  FoldedUpdate update;
  update.base_start = base_start + prefix;
  update.base_end = base_end - suffix;
  update.expected_base = expected.substr(prefix, expected_changed);
  update.current = current.substr(prefix, current_changed);
  // A deletion can leave no literal piece in the interval map.  In that case
  // there is no replacement piece from which to recover provenance, even
  // though the missing Base interval is still an effective update.  Keep the
  // span inside the authenticated Patch chain and mark it as one overwrite;
  // the byte oracle, rather than this diagnostic ordinal, remains the source
  // of reconstruction truth.
  update.effective_revision =
      effective_revision > state.base_revision ? effective_revision
                                                : state.revision;
  update.overwrite_depth = std::max<uint64_t>(1, overwrite_depth);
  update.granularity = expected_changed + current_changed <= 512
                           ? "EXACT_WITH_CONTEXT"
                           : "EXACT_FRAGMENT";
  update.block_id = ProjectionBlockId(state, updates->size(),
                                      update.base_start, update.base_end);
  if (!AttachFoldedLocationContext(state.base, &update)) {
    ++diagnostics->unresolved_anchor_count;
    diagnostics->failure_code = "FOLDED_LOCATION_ANCHOR_AMBIGUOUS";
    diagnostics->failure_reason =
        "bounded Base context does not uniquely identify an effective span";
    return false;
  }
  diagnostics->effective_expected_base_bytes += update.expected_base.size();
  diagnostics->effective_current_bytes += update.current.size();
  diagnostics->anchor_bytes +=
      update.context_before.size() + update.context_after.size();
  diagnostics->location_context_expansion_count +=
      update.location_context_expanded ? 1 : 0;
  diagnostics->max_overwrite_depth =
      std::max(diagnostics->max_overwrite_depth, update.overwrite_depth);
  updates->push_back(std::move(update));
  return true;
}

bool BuildFoldedUpdates(const DocumentState& state,
                        const ReadProjection& projection,
                        std::vector<FoldedUpdate>* updates,
                        FoldedDiagnostics* diagnostics,
                        std::string* reconstructed) {
  updates->clear();
  *diagnostics = FoldedDiagnostics{};
  reconstructed->clear();

  std::vector<FoldPiece> pieces;
  if (!state.base.empty()) {
    FoldPiece base;
    base.from_base = true;
    base.base_end = state.base.size();
    base.latest_revision = state.base_revision;
    pieces.push_back(std::move(base));
  }
  size_t patch_index = 0;
  while (patch_index < state.patches.size()) {
    std::vector<const Patch*> group;
    std::string error;
    if (!CollectCompoundGroup(state.patches, patch_index, &group, &error)) {
      diagnostics->failure_code = "FOLDED_PATCH_GROUP_INVALID";
      diagnostics->failure_reason = error;
      return false;
    }
    for (size_t reverse = group.size(); reverse != 0; --reverse) {
      if (!ApplyPatchToFoldPieces(*group[reverse - 1], &pieces)) {
        diagnostics->failure_code = "FOLDED_INTERVAL_MAP_INVALID";
        diagnostics->failure_reason =
            "Patch coordinates could not be applied to the interval map";
        return false;
      }
    }
    patch_index += group.size();
  }
  if (MaterializeFoldPieces(state.base, pieces) != projection.latest) {
    diagnostics->failure_code = "FOLDED_INTERVAL_MAP_MISMATCH";
    diagnostics->failure_reason =
        "the Patch interval map did not reconstruct native latest bytes";
    return false;
  }

  size_t base_cursor = 0;
  std::string pending_current;
  uint64_t pending_revision = state.base_revision;
  uint64_t pending_depth = 0;
  for (const FoldPiece& piece : pieces) {
    if (!piece.from_base) {
      pending_current.append(piece.current);
      pending_revision = std::max(pending_revision, piece.latest_revision);
      pending_depth = std::max(pending_depth, piece.overwrite_depth);
      continue;
    }
    if (piece.base_start < base_cursor) {
      diagnostics->failure_code = "FOLDED_BASE_INTERVAL_OVERLAP";
      diagnostics->failure_reason = "stable Base intervals overlap";
      return false;
    }
    if (piece.base_start != base_cursor || !pending_current.empty()) {
      if (!AppendMinimalFoldedUpdate(
              state, base_cursor, piece.base_start, pending_current,
              pending_revision, pending_depth, updates, diagnostics)) {
        return false;
      }
    }
    pending_current.clear();
    pending_revision = state.base_revision;
    pending_depth = 0;
    base_cursor = piece.base_end;
  }
  if (base_cursor != state.base.size() || !pending_current.empty()) {
    if (!AppendMinimalFoldedUpdate(state, base_cursor, state.base.size(),
                                   pending_current, pending_revision,
                                   pending_depth, updates, diagnostics)) {
      return false;
    }
  }
  diagnostics->whole_base_range =
      updates->size() == 1 && updates->front().base_start == 0 &&
      updates->front().base_end == state.base.size();
  size_t cursor = 0;
  for (const FoldedUpdate& update : *updates) {
    if (update.base_start < cursor || update.base_end < update.base_start ||
        update.base_end > state.base.size() ||
        state.base.substr(update.base_start,
                          update.base_end - update.base_start) !=
            update.expected_base) {
      return false;
    }
    reconstructed->append(state.base, cursor, update.base_start - cursor);
    reconstructed->append(update.current);
    cursor = update.base_end;
  }
  reconstructed->append(state.base, cursor, state.base.size() - cursor);
  if (*reconstructed != projection.latest) {
    diagnostics->failure_code = "FOLDED_RECONSTRUCTION_MISMATCH";
    diagnostics->failure_reason =
        "Base plus effective intervals did not reconstruct native latest";
    return false;
  }
  return true;
}

std::string FoldedV2Json(const DocumentState& state,
                         const ReadProjection& projection) {
  std::vector<FoldedUpdate> updates;
  FoldedDiagnostics diagnostics;
  std::string reconstructed;
  const bool verified = BuildFoldedUpdates(state, projection, &updates,
                                           &diagnostics, &reconstructed);
  if (!verified) {
    const std::string reason_code = diagnostics.failure_code.empty()
                                        ? "FOLDED_RECONSTRUCTION_MISMATCH"
                                        : diagnostics.failure_code;
    const std::string reason = diagnostics.failure_reason.empty()
                                   ? "effective intervals did not reconstruct latest"
                                   : diagnostics.failure_reason;
    return "{\"effective_updates\":[],\"fallback\":{"
           "\"reason\":" + JsonEscape(reason) +
           ",\"reason_code\":" + JsonEscape(reason_code) +
           ",\"representation_kind\":\"ORDERED\"},"
           "\"history_semantics\":\"CURRENT_EFFECTIVE_ONLY\","
           "\"oracle\":{\"reconstructed_sha256\":null,"
           "\"verified\":false},"
           "\"renderer_version\":\"rockskv.folded-updates.v6\"," 
           "\"representation_kind\":\"FOLDED_UPDATES_V2\","
           "\"status\":\"UNSUPPORTED\","
           "\"summary\":{\"anchor_bytes\":0,"
           "\"derivation\":\"PATCH_INTERVAL_MAP\","
           "\"effective_current_bytes\":0,"
           "\"effective_expected_base_bytes\":0,"
           "\"effective_update_count\":0,"
           "\"history_removed_bytes\":" +
           std::to_string(projection.history_removed_bytes) +
           ",\"history_replacement_bytes\":" +
           std::to_string(projection.history_replacement_bytes) +
           ",\"location_context_expansion_count\":" +
           std::to_string(diagnostics.location_context_expansion_count) +
           ",\"ordered_patch_count\":" +
           std::to_string(projection.hunk_count) +
           ",\"paragraph_expansion_count\":0,"
           "\"unresolved_anchor_count\":" +
           std::to_string(diagnostics.unresolved_anchor_count) +
           ",\"whole_base_range\":false}}";
  }
  std::string encoded = "[";
  size_t folded_bytes = 0;
  for (size_t index = 0; index < updates.size(); ++index) {
    if (index != 0) encoded.push_back(',');
    const FoldedUpdate& update = updates[index];
    folded_bytes += update.current.size();
    encoded +=
        "{\"anchor_unique\":" +
        std::string(update.anchor_unique ? "true" : "false") +
        ",\"base_end_byte\":" + std::to_string(update.base_end) +
        ",\"base_start_byte\":" + std::to_string(update.base_start) +
        ",\"block_id\":" + JsonEscape(update.block_id) +
        ",\"context_after_base64\":" +
        JsonEscape(Base64Encode(update.context_after)) +
        ",\"context_before_base64\":" +
        JsonEscape(Base64Encode(update.context_before)) +
        ",\"current_base64\":" + JsonEscape(Base64Encode(update.current)) +
        ",\"effective_revision\":" +
        std::to_string(update.effective_revision) +
        ",\"expected_base_base64\":" +
        JsonEscape(Base64Encode(update.expected_base)) +
        ",\"granularity\":" + JsonEscape(update.granularity) +
        ",\"location_context_expanded\":" +
        std::string(update.location_context_expanded ? "true" : "false") +
        ",\"overwrite_depth\":" +
        std::to_string(update.overwrite_depth) + "}";
  }
  encoded.push_back(']');
  return "{\"effective_updates\":" + encoded +
         ",\"fallback\":null,"
         "\"history_semantics\":\"CURRENT_EFFECTIVE_ONLY\","
         "\"oracle\":{\"reconstructed_sha256\":" +
         JsonEscape(HashHex(Sha256(reconstructed))) +
         ",\"verified\":true},"
         "\"renderer_version\":\"rockskv.folded-updates.v6\"," 
         "\"representation_kind\":\"FOLDED_UPDATES_V2\","
         "\"status\":\"SUPPORTED\","
         "\"summary\":{\"anchor_bytes\":" +
         std::to_string(diagnostics.anchor_bytes) +
         ",\"derivation\":\"PATCH_INTERVAL_MAP\","
         "\"effective_change_bytes\":" +
         std::to_string(diagnostics.effective_expected_base_bytes +
                        diagnostics.effective_current_bytes) +
         ",\"effective_current_bytes\":" +
         std::to_string(diagnostics.effective_current_bytes) +
         ",\"effective_expected_base_bytes\":" +
         std::to_string(diagnostics.effective_expected_base_bytes) +
         ",\"effective_update_count\":" + std::to_string(updates.size()) +
         ",\"folded_bytes\":" + std::to_string(folded_bytes) +
         ",\"historical_mutation_bytes\":" +
         std::to_string(projection.history_removed_bytes +
                        projection.history_replacement_bytes) +
         ",\"history_removed_bytes\":" +
         std::to_string(projection.history_removed_bytes) +
         ",\"history_replacement_bytes\":" +
         std::to_string(projection.history_replacement_bytes) +
         ",\"location_context_expansion_count\":" +
         std::to_string(diagnostics.location_context_expansion_count) +
         ",\"max_overwrite_depth\":" +
         std::to_string(diagnostics.max_overwrite_depth) +
         ",\"native_payload_data_bytes\":" +
         std::to_string(diagnostics.effective_expected_base_bytes +
                        diagnostics.effective_current_bytes +
                        diagnostics.anchor_bytes) +
         ",\"ordered_patch_count\":" +
         std::to_string(projection.hunk_count) +
         ",\"paragraph_expansion_count\":0,"
         "\"unresolved_anchor_count\":0,"
         "\"whole_base_range\":" +
         std::string(diagnostics.whole_base_range ? "true" : "false") + "}}";
}

std::string ProjectionRepresentationsJson(const std::string& tenant,
                                          const std::string& document,
                                          const DocumentState& state,
                                          const ReadProjection& projection) {
  return "{\"FOLDED_UPDATES_V2\":" + FoldedV2Json(state, projection) +
         ",\"FULL_LATEST\":{\"content_base64\":" +
         JsonEscape(Base64Encode(projection.latest)) +
         ",\"renderer_version\":\"rockskv.full-latest.v1\"" +
         ",\"representation_kind\":\"FULL_LATEST\",\"size_bytes\":" +
         std::to_string(projection.latest.size()) + "},\"LATEST_BLOCKS\":" +
         LatestBlocksJson(state, projection) +
         ",\"ORDERED\":{\"renderer_version\":\"rockskv.ordered.v1\"" +
         ",\"representation_kind\":\"ORDERED\",\"view\":" +
         InferenceJson(tenant, document, state, projection) + "}}";
}

std::string ProjectionBundleJson(const std::string& tenant,
                                 const std::string& document,
                                 const DocumentState& state,
                                 const ReadProjection& projection,
                                 const std::string& representations,
                                 uint64_t decode_ns, uint64_t replay_ns,
                                 uint64_t overlay_ns) {
  return "{\"identity\":{\"base_revision\":" +
         std::to_string(state.base_revision) + ",\"doc_id\":" +
         JsonEscape(document) + ",\"document_epoch\":" +
         std::to_string(state.epoch) + ",\"generation\":" +
         std::to_string(state.generation) + ",\"revision\":" +
         std::to_string(state.revision) + ",\"sha256\":" +
         JsonEscape(HashHex(state.latest_hash)) + ",\"tenant_id\":" +
         JsonEscape(tenant) + "},\"representations\":" + representations +
         ",\"schema\":\"rockskv.native.projection-bundle.v1\"" +
         ",\"work_counters\":{\"compound_revision_count\":" +
         std::to_string(projection.compound_revision_count) +
         ",\"hunk_count\":" + std::to_string(projection.hunk_count) +
         ",\"logical_revision_count\":" +
         std::to_string(projection.logical_revision_count) +
         ",\"ordered_json_build_count\":" +
         std::string(projection.ordered_json_requested ? "1" : "0") +
         ",\"ordered_patch_serialization_count\":" +
         std::to_string(projection.ordered_patch_serializations) +
         ",\"overlay_ns\":" + std::to_string(overlay_ns) +
         ",\"patch_chain_replay_count\":1" +
         ",\"patch_replay_step_count\":" +
         std::to_string(projection.patch_replay_steps) +
         ",\"replay_ns\":" + std::to_string(replay_ns) +
         ",\"state_decode_count\":1,\"state_decode_ns\":" +
         std::to_string(decode_ns) + "}}";
}

std::string StateIdentityJson(const DocumentState& state) {
  return "{\"deleted\":" + std::string(state.deleted ? "true" : "false") +
         ",\"document_epoch\":" + std::to_string(state.epoch) +
         ",\"generation\":" + std::to_string(state.generation) +
         ",\"revision\":" + std::to_string(state.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(state.latest_hash)) + "}";
}

std::string StateIdentityJson(const StateIdentity& identity, bool deleted) {
  return "{\"deleted\":" + std::string(deleted ? "true" : "false") +
         ",\"document_epoch\":" + std::to_string(identity.epoch) +
         ",\"generation\":" + std::to_string(identity.generation) +
         ",\"revision\":" + std::to_string(identity.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(identity.hash)) + "}";
}

std::string MutationJson(const MutationReplay& replay,
                         const std::string& tenant,
                         const std::string& document, bool idempotent) {
  return "{\"doc_id\":" + JsonEscape(document) +
         ",\"document_epoch\":" +
         std::to_string(replay.target.epoch) +
         ",\"generation\":" + std::to_string(replay.target.generation) +
         ",\"idempotent_replay\":" +
         std::string(idempotent ? "true" : "false") +
         ",\"operation\":" +
         JsonEscape(MutationOperationName(replay.operation)) +
         ",\"revision\":" + std::to_string(replay.target.revision) +
         ",\"sha256\":" + JsonEscape(HashHex(replay.target.hash)) +
         ",\"tenant_id\":" + JsonEscape(tenant) + "}";
}

std::string MutationReplayKey(const std::string& key, uint64_t epoch,
                              const std::string& request_id) {
  std::string material("revkv-idempotency-v1\0", 21);
  PutBytes32(key, &material);
  PutU64(epoch, &material);
  PutBytes32(request_id, &material);
  return std::string(kMutationReplayPrefix) + HashHex(Sha256(material));
}

std::string PutMutationReplayKey(const std::string& key,
                                 const std::string& request_id) {
  std::string material("revkv-put-idempotency-v1\0", 25);
  PutBytes32(key, &material);
  PutBytes32(request_id, &material);
  return std::string(kPutMutationReplayPrefix) + HashHex(Sha256(material));
}

std::string LegacyPutQuarantineKey(const std::string& key) {
  std::string material("revkv-legacy-put-quarantine-v1\0", 31);
  PutBytes32(key, &material);
  return std::string(kLegacyPutQuarantinePrefix) + HashHex(Sha256(material));
}

std::string MutationReplayJson(const MutationReplay& replay) {
  const std::string patch =
      replay.operation == MutationOperation::kPatch
          ? "{\"arm_natural_rebase_after_patch\":" +
                std::string(replay.arm_natural_rebase_after_patch ? "true"
                                                                  : "false") +
                ",\"coordinate_system\":" +
                JsonEscape(replay.coordinate_system) +
                ",\"end\":" + std::to_string(replay.request_end) +
                ",\"expected_content_sha256\":" +
                (replay.has_expected_hash
                     ? JsonEscape(HashHex(replay.expected_hash))
                     : "null") +
                ",\"expected_epoch\":" +
                (replay.has_expected_epoch
                     ? std::to_string(replay.expected_epoch)
                     : "null") +
                ",\"expected_generation\":" +
                (replay.has_expected_generation
                     ? std::to_string(replay.expected_generation)
                     : "null") +
                ",\"expected_old_sha256\":" +
                (replay.has_expected_old
                     ? JsonEscape(HashHex(replay.expected_old_hash))
                     : "null") +
                ",\"replacement_sha256\":" +
                JsonEscape(HashHex(replay.replacement_hash)) +
                ",\"result_sha256\":" +
                (replay.has_result_hash
                     ? JsonEscape(HashHex(replay.result_hash))
                     : "null") +
                ",\"start\":" + std::to_string(replay.request_start) + "}"
          : "null";
  return "{\"document_epoch\":" +
         std::to_string(replay.document_epoch) +
         ",\"found\":true,\"operation\":" +
         JsonEscape(MutationOperationName(replay.operation)) +
         ",\"patch\":" + patch + ",\"request_digest\":" +
         JsonEscape(HashHex(replay.request_digest)) +
         ",\"request_id\":" + JsonEscape(replay.request_id) +
         ",\"source\":" +
         (replay.has_source
              ? StateIdentityJson(replay.source, replay.source_deleted)
              : "null") +
         ",\"target\":" +
         StateIdentityJson(replay.target, replay.target_deleted) + "}";
}

std::string MutationOutboxId(const std::string& key, const char* operation,
                             const std::string& request_id,
                             const DocumentState& state_identity) {
  std::string material = key;
  material.push_back('\0');
  material.append(operation);
  material.push_back('\0');
  material.append(request_id);
  PutU64(state_identity.epoch, &material);
  PutU64(state_identity.generation, &material);
  PutU64(state_identity.revision, &material);
  material.append(
      reinterpret_cast<const char*>(state_identity.latest_hash.data()),
      state_identity.latest_hash.size());
  return HashHex(Sha256(material));
}

std::string MutationOutboxJson(const std::string& outbox_id,
                               const char* operation,
                               const std::string& tenant,
                               const std::string& document,
                               const std::string& request_id,
                               const DocumentState* source,
                               const DocumentState& target) {
  return "{\"attempts\":0,\"doc_id\":" + JsonEscape(document) +
         ",\"event\":\"DOCUMENT_MUTATION\",\"operation\":" +
         JsonEscape(operation) + ",\"outbox_id\":" + JsonEscape(outbox_id) +
         ",\"request_id\":" + JsonEscape(request_id) +
         ",\"schema\":\"revkv.native.owner-outbox.v2\",\"source\":" +
         (source == nullptr ? "null" : StateIdentityJson(*source)) +
         ",\"state\":\"COMMITTED\",\"target\":" +
         StateIdentityJson(target) + ",\"tenant_id\":" +
         JsonEscape(tenant) + "}";
}

class DocumentEngine {
 public:
  static NativeResult Open(const std::string& path, bool create_if_missing,
                           std::unique_ptr<DocumentEngine>* result) {
    auto runtime = std::make_shared<RuntimeState>();
    const char* disable_natural_environment =
        std::getenv("ROCKSKV_NATIVE_TEST_ONLY_DISABLE_NATURAL_REBASE");
    const bool disable_natural_rebase =
        disable_natural_environment != nullptr &&
        std::strcmp(disable_natural_environment, "1") == 0;
    runtime->test_only_disable_natural_rebase = disable_natural_rebase;
    const char* force_pending_overflow =
        std::getenv("REVKV_NATIVE_TEST_ONLY_PENDING_PUBLICATION_OVERFLOW");
    if (force_pending_overflow != nullptr &&
        std::strcmp(force_pending_overflow, "1") == 0) {
      runtime->pending_publication_limit = 0;
    }
    auto merge_operator = std::make_shared<DocumentMergeOperator>(runtime);

    DBOptions db_options;
    db_options.create_if_missing = create_if_missing;
    // The owner ledger is an in-place schema migration for databases created
    // by the v1 native library.  Opening an existing DB must be allowed to add
    // this exact RevKV-owned column family even when create_if_missing=false.
    db_options.create_missing_column_families = true;
    db_options.max_subcompactions = 1;
    db_options.max_background_jobs = 2;

    ColumnFamilyOptions default_options;
    ColumnFamilyOptions document_options;
    ColumnFamilyOptions owner_options;
    ColumnFamilyOptions format_guard_options;
    document_options.merge_operator = merge_operator;
    document_options.write_buffer_size = 256 * 1024;
    // A policy intent is published as one regular flush, followed by a
    // no-op merge in the next flush.  Triggering at one L0 file lets RocksDB's
    // normal picker move the base first and then naturally merge the operand;
    // the semantic rewrite still happens only inside CompactionJob.
    document_options.level0_file_num_compaction_trigger = 1;
    std::vector<ColumnFamilyDescriptor> descriptors{
        ColumnFamilyDescriptor(kDefaultColumnFamilyName, default_options),
        ColumnFamilyDescriptor(kDocumentColumnFamily, document_options),
        ColumnFamilyDescriptor(kOwnerColumnFamily, owner_options),
        ColumnFamilyDescriptor(kFormatGuardColumnFamily,
                               format_guard_options)};
    std::vector<ColumnFamilyHandle*> handles;
    DB* db = nullptr;
    Status status = DB::Open(db_options, path, descriptors, &handles, &db);
    if (!status.ok()) return StatusError(status, "open");
    if (handles.size() != 4 || db == nullptr) {
      for (ColumnFamilyHandle* handle : handles) delete handle;
      delete db;
      return Error(REVKV_NATIVE_INTERNAL, "OPEN_INVARIANT",
                   "RocksDB returned an unexpected column-family set");
    }
    std::string database_id;
    status = db->GetDbIdentity(database_id);
    if (!status.ok() || database_id.empty()) {
      for (ColumnFamilyHandle* handle : handles) delete handle;
      delete db;
      return status.ok()
                 ? Error(REVKV_NATIVE_CORRUPTION, "DATABASE_IDENTITY_EMPTY",
                         "RocksDB returned an empty database identity")
                 : StatusError(status, "database identity");
    }
    std::unique_ptr<DocumentEngine> engine(new DocumentEngine(
        path, database_id, db, handles[0], handles[1], handles[2], handles[3],
        std::move(runtime), std::move(merge_operator)));
    NativeResult guard = engine->EnsureFormatGuard();
    if (guard.status != REVKV_NATIVE_OK) return guard;
    NativeResult recovery = engine->RecoverAllPublications();
    if (recovery.status != REVKV_NATIVE_OK) return recovery;
    *result = std::move(engine);
    return Ok("{\"column_family\":\"revkv_documents_v1\",\"database_id\":" +
              JsonEscape(database_id) + ",\"database_path\":" + JsonEscape(path) +
              ",\"diagnostic_runtime\":{\"semantic_rebase_disabled\":" +
              std::string(disable_natural_rebase ? "true" : "false") +
              ",\"source\":\"OPEN_ENVIRONMENT\",\"test_only\":true}" +
              ",\"format_guard\":{\"forward_only\":true,"
              "\"minimum_reader_operand_version\":" +
              std::to_string(kPatchOperandVersion) +
              ",\"schema_version\":" +
              std::to_string(kFormatGuardSchemaVersion) +
              ",\"writer_version\":" + std::to_string(kWriterVersion) +
              "},\"format_guard_column_family\":"
              "\"revkv_format_guard_v3\",\"opened\":true,"
              "\"owner_column_family\":\"revkv_owner_ledger_v2\","
              "\"schema\":\"revkv.native.open-result.v1\"}");
  }

  ~DocumentEngine() {
    if (db_ != nullptr) {
      delete format_guard_cf_;
      delete owner_cf_;
      delete document_cf_;
      delete default_cf_;
      delete db_;
    }
  }

  NativeResult Put(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string encoded_content;
    result = request.RequireString("content_base64", &encoded_content);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string content;
    result = Base64Decode(encoded_content, &content);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!IsValidUtf8(content)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_UTF8",
                   "document content must be valid UTF-8");
    }
    std::string request_id;
    result = request.RequireString("request_id", &request_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (request_id.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REQUEST_ID",
                   "request_id must be non-empty");
    }
    std::unique_lock<std::mutex> lock(write_mutex_);
    std::unique_lock<std::shared_mutex> gate(runtime_->representation_gate);
    result = RejectActiveInferenceLease();
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    result = RecoverPublicationLocked(key);
    if (result.status != REVKV_NATIVE_OK) return result;
    const Hash request_digest = PutRequestDigest(key, content);
    bool global_replay_handled = false;
    result = CheckPutMutationReplay(
        key, request_id, request_digest, tenant, document,
        &global_replay_handled);
    if (result.status != REVKV_NATIVE_OK || global_replay_handled) return result;
    DocumentState prior;
    bool found = false;
    result = LoadRaw(key, &prior, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || prior.deleted) {
      bool legacy_history_unknown = false;
      result = LoadLegacyPutQuarantine(key, &legacy_history_unknown);
      if (result.status != REVKV_NATIVE_OK) return result;
      if (legacy_history_unknown) {
        return Error(
            REVKV_NATIVE_CONFLICT, "LEGACY_PUT_HISTORY_QUARANTINED",
            "this legacy document lost its historical Put request binding; "
            "row-miss recreation is blocked until an explicit migration or "
            "recreate-token API is used",
            "{\"document_epoch\":" +
                std::to_string(found ? prior.epoch : 0) +
                ",\"requires_explicit_recreate_migration\":true}");
      }
    }
    const uint64_t document_epoch =
        found && prior.deleted ? prior.epoch + 1 : (found ? prior.epoch : 1);
    bool replay_handled = false;
    result = CheckMutationReplay(
        key, document_epoch, request_id, MutationOperation::kPut,
        request_digest, tenant, document, &replay_handled);
    if (result.status != REVKV_NATIVE_OK || replay_handled) return result;
    if (found && !prior.deleted) {
      return Error(REVKV_NATIVE_CONFLICT, "DOCUMENT_ALREADY_EXISTS",
                   "put_document only creates a missing or deleted document",
                   "{\"current_revision\":" +
                       std::to_string(prior.revision) + "}");
    }
    DocumentState state;
    state.epoch = document_epoch;
    state.revision = 1;
    state.generation = 1;
    state.base_revision = 1;
    state.base = content;
    state.latest_hash = Sha256(content);
    state.last_request_id = request_id;
    const std::string outbox_id =
        MutationOutboxId(key, "put", request_id, state);
    MutationReplay replay;
    replay.operation = MutationOperation::kPut;
    replay.document_epoch = state.epoch;
    replay.document_key = key;
    replay.request_id = request_id;
    replay.request_digest = request_digest;
    replay.has_source = found;
    replay.source_deleted = found && prior.deleted;
    if (found) replay.source = IdentityOf(prior);
    replay.target = IdentityOf(state);
    WriteBatch batch;
    batch.Put(document_cf_, key, EncodeState(state));
    AppendMutationReplay(&batch, replay);
    result = AppendMutationOutbox(
        &batch, outbox_id,
        MutationOutboxJson(outbox_id, "put", tenant, document, request_id,
                           found ? &prior : nullptr, state));
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    Status status = db_->Write(options, &batch);
    if (!status.ok()) return StatusError(status, "put");
    IncrementWrite();
    AddTrace(runtime_, "{\"event\":\"PUT\",\"key_base64\":" +
                           JsonEscape(Base64Encode(key)) +
                           ",\"revision\":1}");
    return Ok(MutationJson("put", tenant, document, state, false));
  }

  NativeResult PatchDocument(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    Patch patch;
    result = request.RequireUint("expected_revision", &patch.expected_revision);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.RequireUint("start_byte", &patch.start);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.RequireUint("end_byte", &patch.end);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (patch.start > patch.end) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_RANGE",
                   "start_byte must not exceed end_byte");
    }
    std::string replacement_base64;
    result = request.RequireString("replacement_base64", &replacement_base64);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = Base64Decode(replacement_base64, &patch.replacement);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!IsValidUtf8(patch.replacement)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_UTF8",
                   "replacement must be valid UTF-8");
    }
    result = request.RequireString("request_id", &patch.request_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (patch.request_id.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REQUEST_ID",
                   "request_id must be non-empty");
    }
    std::optional<std::string> expected_old_base64;
    result = request.OptionalString("expected_old_base64", &expected_old_base64);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (expected_old_base64.has_value()) {
      result = Base64Decode(*expected_old_base64, &patch.expected_old);
      if (result.status != REVKV_NATIVE_OK) return result;
      patch.has_expected_old = true;
    }
    uint64_t required_epoch = 0;
    result = request.RequireUint("expected_epoch", &required_epoch);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (required_epoch == 0) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_DOCUMENT_EPOCH",
                   "expected_epoch must be positive");
    }
    patch.expected_epoch = required_epoch;
    result = request.OptionalUint("expected_generation", &patch.expected_generation);
    if (result.status != REVKV_NATIVE_OK) return result;
    bool arm_natural_rebase_after_patch = false;
    result = request.OptionalBool("arm_natural_rebase_after_patch", false,
                                  &arm_natural_rebase_after_patch);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::optional<std::string> expected_hash;
    result = request.OptionalString("expected_content_sha256", &expected_hash);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (expected_hash.has_value()) {
      Hash parsed{};
      if (!ParseHashHex(*expected_hash, &parsed)) {
        return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                     "expected_content_sha256 must be lowercase hex");
      }
      patch.expected_hash = parsed;
    }
    if (patch.start == patch.end && !patch.replacement.empty()) {
      patch.kind = PatchKind::kInsert;
    } else if (patch.start != patch.end && patch.replacement.empty()) {
      patch.kind = PatchKind::kDelete;
    } else {
      patch.kind = PatchKind::kReplace;
    }
    std::optional<std::string> requested_coordinate_system;
    result = request.OptionalString("request_coordinate_system",
                                    &requested_coordinate_system);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string coordinate_system =
        requested_coordinate_system.value_or("byte");
    if (coordinate_system != "byte" && coordinate_system != "char" &&
        coordinate_system != "document") {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
                   "INVALID_REQUEST_COORDINATE_SYSTEM",
                   "request_coordinate_system must be byte, char, or document");
    }
    std::optional<uint64_t> requested_start;
    std::optional<uint64_t> requested_end;
    result = request.OptionalUint("request_start", &requested_start);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.OptionalUint("request_end", &requested_end);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (requested_start.has_value() != requested_end.has_value()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
                   "INCOMPLETE_REQUEST_COORDINATES",
                   "request_start and request_end must be supplied together");
    }
    uint64_t request_start = coordinate_system == "byte" ? patch.start : 0;
    uint64_t request_end = coordinate_system == "byte" ? patch.end : 0;
    if (requested_start.has_value()) {
      request_start = *requested_start;
      request_end = *requested_end;
    }
    if (request_start > request_end ||
        (coordinate_system == "char" && !requested_start.has_value())) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
                   "INVALID_REQUEST_COORDINATES",
                   "request coordinates are incomplete or reversed");
    }
    std::optional<std::string> result_hash_text;
    result = request.OptionalString("result_content_sha256", &result_hash_text);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::optional<Hash> result_hash;
    if (result_hash_text.has_value()) {
      Hash parsed{};
      if (!ParseHashHex(*result_hash_text, &parsed)) {
        return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                     "result_content_sha256 must be lowercase hex");
      }
      result_hash = parsed;
    }

    std::unique_lock<std::mutex> lock(write_mutex_);
    std::unique_lock<std::shared_mutex> gate(runtime_->representation_gate);
    result = RejectActiveInferenceLease();
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    result = RecoverPublicationLocked(key);
    if (result.status != REVKV_NATIVE_OK) return result;
    DocumentState state;
    bool found = false;
    result = LoadRaw(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    const uint64_t replay_epoch = *patch.expected_epoch;
    const Hash request_digest = PatchRequestDigest(
        key, patch, coordinate_system, request_start, request_end, result_hash);
    bool replay_handled = false;
    result = CheckMutationReplay(
        key, replay_epoch, patch.request_id, MutationOperation::kPatch,
        request_digest, tenant, document, &replay_handled);
    if (result.status != REVKV_NATIVE_OK || replay_handled) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    if (state.epoch != replay_epoch) {
      return Error(REVKV_NATIVE_CONFLICT, "PATCH_CONFLICT",
                   "expected_epoch does not match current epoch",
                   "{\"current_revision\":" +
                       std::to_string(state.revision) + "}");
    }
    if (state.epoch == replay_epoch &&
        LegacyStateContainsRequestId(state, patch.request_id)) {
      return Error(
          REVKV_NATIVE_CONFLICT, "MUTATION_IDEMPOTENCY_UNVERIFIABLE",
          "request_id is visible in legacy state without a durable replay "
          "record; refusing to guess its operation or result");
    }
    const DocumentState source = state;
    std::string message;
    ApplyResult applied = ApplyPatch(patch, &state, &message);
    if (applied == ApplyResult::kIdempotent) {
      return Ok(MutationJson("patch", tenant, document, state, true));
    }
    if (applied == ApplyResult::kConflict) {
      return Error(REVKV_NATIVE_CONFLICT, "PATCH_CONFLICT", message,
                   "{\"current_revision\":" +
                       std::to_string(state.revision) + "}");
    }
    if (applied == ApplyResult::kCorruption) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", message);
    }
    if (arm_natural_rebase_after_patch) {
      state.natural_rebase_intent = true;
      state.natural_rebase_source.epoch = state.epoch;
      state.natural_rebase_source.generation = state.generation;
      state.natural_rebase_source.revision = state.revision;
      state.natural_rebase_source.hash = state.latest_hash;
    }
    if (result_hash.has_value() && state.latest_hash != *result_hash) {
      return Error(REVKV_NATIVE_CONFLICT, "PATCH_RESULT_CONFLICT",
                   "result_content_sha256 does not match the patched document");
    }
    const std::string outbox_id =
        MutationOutboxId(key, "patch", patch.request_id, state);
    MutationReplay replay;
    replay.operation = MutationOperation::kPatch;
    replay.document_epoch = state.epoch;
    replay.document_key = key;
    replay.request_id = patch.request_id;
    replay.request_digest = request_digest;
    replay.has_source = true;
    replay.source = IdentityOf(source);
    replay.target = IdentityOf(state);
    replay.coordinate_system = coordinate_system;
    replay.request_start = request_start;
    replay.request_end = request_end;
    replay.has_expected_old = patch.has_expected_old;
    replay.expected_old_hash = Sha256(patch.expected_old);
    replay.replacement_hash = Sha256(patch.replacement);
    replay.has_result_hash = result_hash.has_value();
    replay.result_hash = result_hash.value_or(Hash{});
    replay.arm_natural_rebase_after_patch = arm_natural_rebase_after_patch;
    replay.has_expected_epoch = patch.expected_epoch.has_value();
    replay.expected_epoch = patch.expected_epoch.value_or(0);
    replay.has_expected_generation = patch.expected_generation.has_value();
    replay.expected_generation = patch.expected_generation.value_or(0);
    replay.has_expected_hash = patch.expected_hash.has_value();
    replay.expected_hash = patch.expected_hash.value_or(Hash{});
    WriteBatch batch;
    batch.Merge(document_cf_, key,
                EncodeOperand(std::vector<Patch>{patch},
                              arm_natural_rebase_after_patch));
    AppendMutationReplay(&batch, replay);
    result = AppendMutationOutbox(
        &batch, outbox_id,
        MutationOutboxJson(outbox_id, "patch", tenant, document,
                           patch.request_id, &source, state));
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    Status status = db_->Write(options, &batch);
    if (!status.ok()) return StatusError(status, "merge");
    {
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      ++runtime_->trace.db_merge_calls;
      ++runtime_->trace.dbimpl_write_calls;
    }
    AddTrace(runtime_, "{\"event\":\"MERGE\",\"key_base64\":" +
                           JsonEscape(Base64Encode(key)) +
                           ",\"natural_rebase_armed\":" +
                           std::string(arm_natural_rebase_after_patch ? "true"
                                                                     : "false") +
                           ",\"revision\":" +
                           std::to_string(state.revision) + "}");
    return Ok(MutationJson("patch", tenant, document, state, false));
  }

  NativeResult PatchDocumentMulti(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    uint64_t expected_revision = 0;
    result = request.RequireUint("expected_revision", &expected_revision);
    if (result.status != REVKV_NATIVE_OK) return result;
    uint64_t expected_epoch = 0;
    result = request.RequireUint("expected_epoch", &expected_epoch);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (expected_epoch == 0) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_DOCUMENT_EPOCH",
                   "expected_epoch must be positive");
    }
    std::string request_id;
    result = request.RequireString("request_id", &request_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (request_id.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REQUEST_ID",
                   "request_id must be non-empty");
    }
    std::string encoded_hunks_base64;
    result = request.RequireString("compound_hunks_base64",
                                   &encoded_hunks_base64);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string encoded_hunks;
    result = Base64Decode(encoded_hunks_base64, &encoded_hunks);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::vector<Patch> patches;
    result = DecodeCompoundHunks(encoded_hunks, &patches);
    if (result.status != REVKV_NATIVE_OK) return result;

    std::optional<uint64_t> expected_generation;
    result = request.OptionalUint("expected_generation", &expected_generation);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string expected_hash_text;
    result = request.RequireString("expected_content_sha256",
                                   &expected_hash_text);
    if (result.status != REVKV_NATIVE_OK) return result;
    Hash expected_hash{};
    if (!ParseHashHex(expected_hash_text, &expected_hash)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                   "expected_content_sha256 must be lowercase hex");
    }
    std::string result_hash_text;
    result = request.RequireString("result_content_sha256", &result_hash_text);
    if (result.status != REVKV_NATIVE_OK) return result;
    Hash result_hash{};
    if (!ParseHashHex(result_hash_text, &result_hash)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                   "result_content_sha256 must be lowercase hex");
    }
    bool arm_natural_rebase_after_patch = false;
    result = request.OptionalBool("arm_natural_rebase_after_patch", false,
                                  &arm_natural_rebase_after_patch);
    if (result.status != REVKV_NATIVE_OK) return result;
    for (Patch& patch : patches) {
      patch.expected_revision = expected_revision;
      patch.expected_epoch = expected_epoch;
      patch.expected_generation = expected_generation;
      patch.expected_hash = expected_hash;
      patch.request_id = request_id;
    }

    std::unique_lock<std::mutex> lock(write_mutex_);
    std::unique_lock<std::shared_mutex> gate(runtime_->representation_gate);
    result = RejectActiveInferenceLease();
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    result = RecoverPublicationLocked(key);
    if (result.status != REVKV_NATIVE_OK) return result;
    const Hash request_digest = CompoundPatchRequestDigest(
        key, encoded_hunks, expected_revision, expected_epoch,
        expected_generation, expected_hash, result_hash);
    bool replay_handled = false;
    result = CheckMutationReplay(
        key, expected_epoch, request_id, MutationOperation::kPatch,
        request_digest, tenant, document, &replay_handled);
    if (result.status != REVKV_NATIVE_OK || replay_handled) return result;
    DocumentState state;
    bool found = false;
    result = LoadRaw(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    if (state.epoch != expected_epoch) {
      return Error(REVKV_NATIVE_CONFLICT, "PATCH_CONFLICT",
                   "expected_epoch does not match current epoch",
                   "{\"current_revision\":" +
                       std::to_string(state.revision) + "}");
    }
    if (LegacyStateContainsRequestId(state, request_id)) {
      return Error(
          REVKV_NATIVE_CONFLICT, "MUTATION_IDEMPOTENCY_UNVERIFIABLE",
          "request_id is visible in legacy state without a durable replay "
          "record; refusing to guess its operation or result");
    }
    const DocumentState source = state;
    std::string message;
    ApplyResult applied = ApplyCompoundPatches(patches, &state, &message);
    if (applied == ApplyResult::kIdempotent) {
      return Ok(MutationJson("patch", tenant, document, state, true));
    }
    if (applied == ApplyResult::kConflict) {
      return Error(REVKV_NATIVE_CONFLICT, "PATCH_CONFLICT", message,
                   "{\"current_revision\":" +
                       std::to_string(state.revision) + "}");
    }
    if (applied == ApplyResult::kCorruption) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", message);
    }
    if (state.latest_hash != result_hash) {
      return Error(REVKV_NATIVE_CONFLICT, "PATCH_RESULT_CONFLICT",
                   "result_content_sha256 does not match the compound result");
    }
    if (arm_natural_rebase_after_patch) {
      state.natural_rebase_intent = true;
      state.natural_rebase_source = IdentityOf(state);
    }
    const std::string outbox_id =
        MutationOutboxId(key, "patch", request_id, state);
    MutationReplay replay;
    replay.operation = MutationOperation::kPatch;
    replay.document_epoch = state.epoch;
    replay.document_key = key;
    replay.request_id = request_id;
    replay.request_digest = request_digest;
    replay.has_source = true;
    replay.source = IdentityOf(source);
    replay.target = IdentityOf(state);
    replay.coordinate_system = "compound-document";
    replay.request_start = 0;
    replay.request_end = 0;
    replay.replacement_hash = Sha256(encoded_hunks);
    replay.has_result_hash = true;
    replay.result_hash = result_hash;
    replay.arm_natural_rebase_after_patch = arm_natural_rebase_after_patch;
    replay.has_expected_epoch = true;
    replay.expected_epoch = expected_epoch;
    replay.has_expected_generation = expected_generation.has_value();
    replay.expected_generation = expected_generation.value_or(0);
    replay.has_expected_hash = true;
    replay.expected_hash = expected_hash;
    WriteBatch batch;
    batch.Merge(document_cf_, key,
                EncodeOperand(patches, arm_natural_rebase_after_patch));
    AppendMutationReplay(&batch, replay);
    result = AppendMutationOutbox(
        &batch, outbox_id,
        MutationOutboxJson(outbox_id, "patch", tenant, document, request_id,
                           &source, state));
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    Status status = db_->Write(options, &batch);
    if (!status.ok()) return StatusError(status, "merge compound");
    {
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      ++runtime_->trace.db_merge_calls;
      ++runtime_->trace.dbimpl_write_calls;
    }
    AddTrace(runtime_,
             "{\"event\":\"MERGE_COMPOUND\",\"hunk_count\":" +
                 std::to_string(patches.size()) + ",\"key_base64\":" +
                 JsonEscape(Base64Encode(key)) +
                 ",\"natural_rebase_armed\":" +
                 std::string(arm_natural_rebase_after_patch ? "true"
                                                             : "false") +
                 ",\"revision\":" + std::to_string(state.revision) + "}");
    return Ok("{\"compound_revision\":true,\"doc_id\":" +
              JsonEscape(document) + ",\"document_epoch\":" +
              std::to_string(state.epoch) + ",\"generation\":" +
              std::to_string(state.generation) + ",\"hunk_count\":" +
              std::to_string(patches.size()) +
              ",\"idempotent_replay\":false,\"operation\":\"patch\"" +
              ",\"revision\":" + std::to_string(state.revision) +
              ",\"sha256\":" + JsonEscape(HashHex(state.latest_hash)) +
              ",\"tenant_id\":" + JsonEscape(tenant) + "}");
  }

  NativeResult GetLatest(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    DocumentState state;
    bool found = false;
    result = RecoverPublicationLocked(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    // Recovery already decoded the authoritative state while write_mutex_ was
    // held.  Reusing it avoids a second DB::Get/DecodeState and preserves a
    // clear linearization point for this direct read.
    write_lock.unlock();
    std::string latest;
    std::string error;
    if (!Materialize(state, &latest, &error)) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", error);
    }
    return Ok(LatestJson(tenant, document, state, latest));
  }

  NativeResult GetInferenceView(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    DocumentState state;
    bool found = false;
    result = RecoverPublicationLocked(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    // Pin before releasing the writer mutex.  Both the returned view and all
    // validation below use the exact state already decoded by recovery.
    runtime_->pins.fetch_add(1, std::memory_order_acq_rel);
    write_lock.unlock();
    struct PinGuard {
      std::shared_ptr<RuntimeState> runtime;
      ~PinGuard() { runtime->pins.fetch_sub(1, std::memory_order_acq_rel); }
    } pin{runtime_};
    ReadProjection projection;
    std::string error;
    if (!BuildReadProjection(state, true, false, &projection, &error)) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", error);
    }
    {
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      ++runtime_->trace.projection_ordered_json_builds;
      runtime_->trace.projection_ordered_patch_serializations +=
          projection.ordered_patch_serializations;
    }
    return Ok(InferenceJson(tenant, document, state, projection));
  }

  NativeResult GetPolicyMetadata(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    DocumentState state;
    bool found = false;
    result = RecoverPublicationLocked(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    // This policy read intentionally does not Materialize(), replay patches,
    // serialize Patch payloads, or construct any inference representation.
    // Recovery supplies the authoritative, version-bound identity under the
    // same mutation gates used by the full read paths.
    return Ok(PolicyMetadataJson(tenant, document, state));
  }

  NativeResult GetProjectionBundle(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    DocumentState state;
    bool found = false;
    uint64_t decode_ns = 0;
    result = RecoverPublicationLocked(key, &state, &found, &decode_ns);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    // Acquire the mutation fence before releasing write_mutex_.  The state
    // decoded by recovery is therefore the exact protected snapshot used by
    // every representation below; no second DB::Get/DecodeState is needed.
    runtime_->pins.fetch_add(1, std::memory_order_acq_rel);
    write_lock.unlock();
    struct PinGuard {
      std::shared_ptr<RuntimeState> runtime;
      ~PinGuard() { runtime->pins.fetch_sub(1, std::memory_order_acq_rel); }
    } pin{runtime_};
    ReadProjection projection;
    std::string error;
    const auto replay_start = std::chrono::steady_clock::now();
    const bool projected =
        BuildReadProjection(state, true, true, &projection, &error);
    const auto replay_end = std::chrono::steady_clock::now();
    const uint64_t replay_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(replay_end -
                                                             replay_start)
            .count());
    if (!projected) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", error);
    }
    const auto overlay_start = std::chrono::steady_clock::now();
    const std::string representations = ProjectionRepresentationsJson(
        tenant, document, state, projection);
    const auto overlay_end = std::chrono::steady_clock::now();
    const uint64_t overlay_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(overlay_end -
                                                             overlay_start)
            .count());
    {
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      ++runtime_->trace.projection_bundle_calls;
      ++runtime_->trace.projection_bundle_state_decodes;
      ++runtime_->trace.projection_bundle_patch_chain_replays;
      runtime_->trace.projection_bundle_patch_steps +=
          projection.patch_replay_steps;
      runtime_->trace.projection_bundle_decode_ns += decode_ns;
      runtime_->trace.projection_bundle_replay_ns += replay_ns;
      runtime_->trace.projection_bundle_overlay_ns += overlay_ns;
      ++runtime_->trace.projection_ordered_json_builds;
      runtime_->trace.projection_ordered_patch_serializations +=
          projection.ordered_patch_serializations;
    }
    AddTrace(runtime_,
             "{\"event\":\"PROJECTION_BUNDLE\",\"generation\":" +
                 std::to_string(state.generation) +
                 ",\"latest_blocks_status\":" +
                 JsonEscape(projection.overlay_supported ? "SUPPORTED"
                                                         : "UNSUPPORTED") +
                 ",\"patch_replay_steps\":" +
                 std::to_string(projection.patch_replay_steps) +
                 ",\"revision\":" + std::to_string(state.revision) + "}");
    return Ok(ProjectionBundleJson(tenant, document, state, projection,
                                   representations, decode_ns, replay_ns,
                                   overlay_ns));
  }

  NativeResult BeginInference(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    DocumentState state;
    bool found = false;
    result = RecoverPublicationLocked(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    // The shared representation gate prevents mutation until the lease below
    // is installed; no second DB read is needed after recovery.
    write_lock.unlock();
    ReadProjection projection;
    std::string error;
    if (!BuildReadProjection(state, true, false, &projection, &error)) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", error);
    }
    {
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      ++runtime_->trace.projection_ordered_json_builds;
      runtime_->trace.projection_ordered_patch_serializations +=
          projection.ordered_patch_serializations;
    }
    uint64_t lease_id = 0;
    {
      std::lock_guard<std::mutex> lock(runtime_->inference_lease_mutex);
      if (runtime_->next_inference_lease_id == 0) {
        return Error(REVKV_NATIVE_INTERNAL, "INFERENCE_LEASE_EXHAUSTED",
                     "inference lease identifiers are exhausted");
      }
      lease_id = runtime_->next_inference_lease_id++;
      StateIdentity identity;
      identity.epoch = state.epoch;
      identity.generation = state.generation;
      identity.revision = state.revision;
      identity.hash = state.latest_hash;
      runtime_->inference_leases.emplace(lease_id, identity);
      runtime_->pins.fetch_add(1, std::memory_order_release);
    }
    AddTrace(runtime_,
             "{\"event\":\"INFERENCE_LEASE_BEGIN\",\"lease_id\":" +
                 std::to_string(lease_id) + ",\"revision\":" +
                 std::to_string(state.revision) + "}");
    return Ok("{\"lease_id\":" + std::to_string(lease_id) +
              ",\"view\":" +
              InferenceJson(tenant, document, state, projection) + "}");
  }

  NativeResult EndInference(const JsonObject& request) {
    uint64_t lease_id = 0;
    NativeResult result = request.RequireUint("lease_id", &lease_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    bool erased = false;
    {
      std::lock_guard<std::mutex> lock(runtime_->inference_lease_mutex);
      erased = runtime_->inference_leases.erase(lease_id) == 1;
      if (erased) runtime_->pins.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (!erased) {
      return Error(REVKV_NATIVE_NOT_FOUND, "INFERENCE_LEASE_NOT_FOUND",
                   "inference lease is absent or already ended");
    }
    AddTrace(runtime_,
             "{\"event\":\"INFERENCE_LEASE_END\",\"lease_id\":" +
                 std::to_string(lease_id) + "}");
    return Ok("{\"ended\":true,\"lease_id\":" +
              std::to_string(lease_id) + "}");
  }

  NativeResult Rebase(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string request_id;
    result = request.RequireString("request_id", &request_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (request_id.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REQUEST_ID",
                   "request_id must be non-empty");
    }
    std::optional<uint64_t> expected_revision;
    std::optional<uint64_t> expected_epoch;
    std::optional<uint64_t> expected_generation;
    result = request.OptionalUint("expected_revision", &expected_revision);
    if (result.status != REVKV_NATIVE_OK) return result;
    uint64_t required_epoch = 0;
    result = request.RequireUint("expected_epoch", &required_epoch);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (required_epoch == 0) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_DOCUMENT_EPOCH",
                   "expected_epoch must be positive");
    }
    expected_epoch = required_epoch;
    result = request.OptionalUint("expected_generation", &expected_generation);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::optional<std::string> expected_hash;
    result = request.OptionalString("expected_content_sha256", &expected_hash);
    if (result.status != REVKV_NATIVE_OK) return result;
    Hash parsed_hash{};
    if (expected_hash.has_value() && !ParseHashHex(*expected_hash, &parsed_hash)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                   "expected_content_sha256 must be lowercase hex");
    }
    std::optional<Hash> parsed_expected_hash;
    if (expected_hash.has_value()) parsed_expected_hash = parsed_hash;
    std::optional<std::string> requested_reason;
    result = request.OptionalString("reason", &requested_reason);
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string reason = requested_reason.value_or("manual");
    if (reason.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REASON",
                   "rebase reason must be non-empty");
    }

    std::unique_lock<std::mutex> lock(write_mutex_);
    std::unique_lock<std::shared_mutex> gate(runtime_->representation_gate);
    result = RejectActiveInferenceLease();
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    result = RecoverPublicationLocked(key);
    if (result.status != REVKV_NATIVE_OK) return result;
    DocumentState state;
    bool found = false;
    result = LoadRaw(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    const uint64_t replay_epoch = *expected_epoch;
    const Hash request_digest = RebaseRequestDigest(
        key, expected_revision, expected_epoch, expected_generation,
        parsed_expected_hash, reason);
    bool replay_handled = false;
    result = CheckMutationReplay(
        key, replay_epoch, request_id, MutationOperation::kRebase,
        request_digest, tenant, document, &replay_handled);
    if (result.status != REVKV_NATIVE_OK || replay_handled) return result;
    if (!found || state.deleted) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    if (state.epoch == replay_epoch &&
        LegacyStateContainsRequestId(state, request_id)) {
      return Error(
          REVKV_NATIVE_CONFLICT, "MUTATION_IDEMPOTENCY_UNVERIFIABLE",
          "request_id is visible in legacy state without a durable replay "
          "record; refusing to guess its operation or result");
    }
    if ((expected_revision.has_value() && state.revision != *expected_revision) ||
        (expected_epoch.has_value() && state.epoch != *expected_epoch) ||
        (expected_generation.has_value() &&
         state.generation != *expected_generation) ||
        (expected_hash.has_value() && state.latest_hash != parsed_hash)) {
      return Error(REVKV_NATIVE_CONFLICT, "REBASE_SOURCE_CONFLICT",
                   "rebase source identity is no longer current",
                   "{\"current_generation\":" +
                       std::to_string(state.generation) +
                       ",\"current_revision\":" +
                       std::to_string(state.revision) + "}");
    }
    const DocumentState source = state;
    std::string latest;
    std::string error;
    if (!Materialize(state, &latest, &error)) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION", error);
    }
    state.base = std::move(latest);
    state.base_revision = state.revision;
    ++state.generation;
    state.patches.clear();
    state.natural_rebase_intent = false;
    state.rebase_publication_pending = false;
    state.policy_patch_bytes = 0;
    state.natural_rebase_source = StateIdentity{};
    state.rebase_publication_source = StateIdentity{};
    state.last_request_id = request_id;
    const std::string outbox_id =
        MutationOutboxId(key, "rebase", request_id, state);
    MutationReplay replay;
    replay.operation = MutationOperation::kRebase;
    replay.document_epoch = state.epoch;
    replay.document_key = key;
    replay.request_id = request_id;
    replay.request_digest = request_digest;
    replay.has_source = true;
    replay.source = IdentityOf(source);
    replay.target = IdentityOf(state);
    WriteBatch batch;
    batch.Put(document_cf_, key, EncodeState(state));
    AppendMutationReplay(&batch, replay);
    result = AppendMutationOutbox(
        &batch, outbox_id,
        MutationOutboxJson(outbox_id, "rebase", tenant, document, request_id,
                           &source, state));
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    Status status = db_->Write(options, &batch);
    if (!status.ok()) return StatusError(status, "rebase publish");
    {
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      ++runtime_->trace.cpu_rebases;
      ++runtime_->trace.dbimpl_write_calls;
    }
    AddTrace(runtime_, "{\"event\":\"CPU_REBASE_PUBLISHED\",\"generation\":" +
                           std::to_string(state.generation) +
                           ",\"key_base64\":" +
                           JsonEscape(Base64Encode(key)) + "}");
    return Ok(MutationJson("rebase", tenant, document, state, false));
  }

  NativeResult DeleteDocument(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string request_id;
    result = request.RequireString("request_id", &request_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (request_id.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REQUEST_ID",
                   "request_id must be non-empty");
    }
    uint64_t expected_revision = 0;
    result = request.RequireUint("expected_revision", &expected_revision);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::optional<uint64_t> expected_epoch;
    uint64_t required_epoch = 0;
    result = request.RequireUint("expected_epoch", &required_epoch);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (required_epoch == 0) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_DOCUMENT_EPOCH",
                   "expected_epoch must be positive");
    }
    expected_epoch = required_epoch;
    std::optional<std::string> expected_hash;
    result = request.OptionalString("expected_content_sha256", &expected_hash);
    if (result.status != REVKV_NATIVE_OK) return result;
    Hash parsed_hash{};
    if (expected_hash.has_value() && !ParseHashHex(*expected_hash, &parsed_hash)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                   "expected_content_sha256 must be lowercase hex");
    }
    std::optional<Hash> parsed_expected_hash;
    if (expected_hash.has_value()) parsed_expected_hash = parsed_hash;
    std::unique_lock<std::mutex> lock(write_mutex_);
    std::unique_lock<std::shared_mutex> gate(runtime_->representation_gate);
    result = RejectActiveInferenceLease();
    if (result.status != REVKV_NATIVE_OK) return result;
    const std::string key = DocumentKey(tenant, document);
    result = RecoverPublicationLocked(key);
    if (result.status != REVKV_NATIVE_OK) return result;
    DocumentState state;
    bool found = false;
    result = LoadRaw(key, &state, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    const uint64_t replay_epoch = *expected_epoch;
    const Hash request_digest = DeleteRequestDigest(
        key, expected_revision, expected_epoch, parsed_expected_hash);
    bool replay_handled = false;
    result = CheckMutationReplay(
        key, replay_epoch, request_id, MutationOperation::kDelete,
        request_digest, tenant, document, &replay_handled);
    if (result.status != REVKV_NATIVE_OK || replay_handled) return result;
    if (!found) {
      return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                   "document does not exist");
    }
    if (state.epoch == replay_epoch &&
        LegacyStateContainsRequestId(state, request_id)) {
      return Error(
          REVKV_NATIVE_CONFLICT, "MUTATION_IDEMPOTENCY_UNVERIFIABLE",
          "request_id is visible in legacy state without a durable replay "
          "record; refusing to guess its operation or result");
    }
    if (state.deleted || state.revision != expected_revision ||
        (expected_epoch.has_value() && state.epoch != *expected_epoch) ||
        (expected_hash.has_value() && state.latest_hash != parsed_hash)) {
      return Error(REVKV_NATIVE_CONFLICT, "DELETE_CONFLICT",
                   "delete source identity is no longer current");
    }
    const DocumentState source = state;
    ++state.revision;
    ++state.generation;
    state.deleted = true;
    state.base.clear();
    state.base_revision = state.revision;
    state.patches.clear();
    state.natural_rebase_intent = false;
    state.rebase_publication_pending = false;
    state.policy_patch_bytes = 0;
    state.natural_rebase_source = StateIdentity{};
    state.rebase_publication_source = StateIdentity{};
    state.latest_hash = Sha256(state.base);
    state.last_request_id = request_id;
    const std::string outbox_id =
        MutationOutboxId(key, "delete", request_id, state);
    MutationReplay replay;
    replay.operation = MutationOperation::kDelete;
    replay.document_epoch = state.epoch;
    replay.document_key = key;
    replay.request_id = request_id;
    replay.request_digest = request_digest;
    replay.has_source = true;
    replay.source = IdentityOf(source);
    replay.target_deleted = true;
    replay.target = IdentityOf(state);
    WriteBatch batch;
    batch.Put(document_cf_, key, EncodeState(state));
    AppendMutationReplay(&batch, replay);
    result = AppendMutationOutbox(
        &batch, outbox_id,
        MutationOutboxJson(outbox_id, "delete", tenant, document, request_id,
                           &source, state));
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    Status status = db_->Write(options, &batch);
    if (!status.ok()) return StatusError(status, "delete");
    IncrementWrite();
    return Ok(MutationJson("delete", tenant, document, state, false));
  }

  NativeResult Compact(const JsonObject& request) {
    bool integrated = false;
    NativeResult result =
        request.OptionalBool("integrated", false, &integrated);
    if (result.status != REVKV_NATIVE_OK) return result;
    bool arm_only = false;
    result = request.OptionalBool("arm_only", false, &arm_only);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::optional<std::string> qualified_plan_hash;
    result = request.OptionalString("qualified_plan_sha256", &qualified_plan_hash);
    if (result.status != REVKV_NATIVE_OK) return result;
    Hash parsed_plan_hash{};
    if ((arm_only && (!integrated || !qualified_plan_hash.has_value() ||
                     !ParseHashHex(*qualified_plan_hash, &parsed_plan_hash))) ||
        (!arm_only && qualified_plan_hash.has_value())) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SOURCE_BOUND_PLAN",
                   "arm_only requires integrated and a qualified plan SHA256");
    }

    std::optional<std::string> tenant;
    std::optional<std::string> document;
    result = request.OptionalString("tenant_id", &tenant);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.OptionalString("doc_id", &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (tenant.has_value() != document.has_value()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INCOMPLETE_IDENTITY",
                   "tenant_id and doc_id must be supplied together");
    }

    std::optional<std::string> target_key;
    if (tenant.has_value()) {
      std::string validated_tenant;
      std::string validated_document;
      result = RequireIdentity(request, &validated_tenant, &validated_document);
      if (result.status != REVKV_NATIVE_OK) return result;
      target_key = DocumentKey(validated_tenant, validated_document);
    }
    if (integrated && !target_key.has_value()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
                   "INTEGRATED_SCOPE_REQUIRED",
                   "integrated compaction requires tenant_id and doc_id");
    }
    std::optional<uint64_t> expected_revision;
    std::optional<uint64_t> expected_epoch;
    std::optional<uint64_t> expected_generation;
    std::optional<std::string> expected_hash;
    result = request.OptionalUint("expected_revision", &expected_revision);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.OptionalUint("expected_epoch", &expected_epoch);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.OptionalUint("expected_generation", &expected_generation);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.OptionalString("expected_content_sha256", &expected_hash);
    if (result.status != REVKV_NATIVE_OK) return result;
    const bool complete_source_identity = expected_revision.has_value() &&
                                          expected_epoch.has_value() &&
                                          expected_generation.has_value() &&
                                          expected_hash.has_value();
    const bool any_source_identity = expected_revision.has_value() ||
                                     expected_epoch.has_value() ||
                                     expected_generation.has_value() ||
                                     expected_hash.has_value();
    if (integrated && !complete_source_identity) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
                   "COMPACTION_SOURCE_IDENTITY_REQUIRED",
                   "integrated compaction requires epoch, generation, "
                   "revision, and content hash");
    }
    if (!integrated && any_source_identity) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
                   "UNEXPECTED_COMPACTION_SOURCE_IDENTITY",
                   "physical compaction cannot carry a rebase source identity");
    }
    CompactionSourceIdentity source;
    if (integrated) {
      source.epoch = *expected_epoch;
      source.generation = *expected_generation;
      source.revision = *expected_revision;
      if (!ParseHashHex(*expected_hash, &source.hash)) {
        return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_SHA256",
                     "expected_content_sha256 must be lowercase hex");
      }
    }

    // Global order: any path that needs both locks takes write_mutex_ first.
    // Compact keeps write_mutex_ while it waits for its RocksDB job, so a
    // reader must never hold representation_gate while waiting for this lock.
    std::unique_lock<std::mutex> lock(write_mutex_);
    std::unique_lock<std::shared_mutex> arm_gate(
        runtime_->representation_gate, std::defer_lock);
    std::shared_lock<std::shared_mutex> physical_gate(
        runtime_->representation_gate, std::defer_lock);
    if (integrated) {
      arm_gate.lock();
      result = RejectActiveInferenceLease();
      if (result.status != REVKV_NATIVE_OK) return result;
    } else {
      // Flush() below may schedule an ordinary CompactionJob before the
      // explicit manual range job starts.  Keep every such job physical for
      // the duration of this call, otherwise the flush job could publish the
      // armed semantic intent and make a KEEP request appear to be its owner.
      physical_gate.lock();
    }
    std::shared_ptr<CompactionCallState> call;
    Status status;
    if (integrated) {
      DocumentState current;
      bool found = false;
      result = LoadRaw(*target_key, &current, &found);
      if (result.status != REVKV_NATIVE_OK) return result;
      if (!found || current.deleted) {
        return Error(REVKV_NATIVE_NOT_FOUND, "DOCUMENT_NOT_FOUND",
                     "integrated compaction target does not exist");
      }
      if (current.epoch != source.epoch ||
          current.generation != source.generation ||
          current.revision != source.revision ||
          current.latest_hash != source.hash) {
        return Error(
            REVKV_NATIVE_CONFLICT, "COMPACTION_SOURCE_CONFLICT",
            "integrated compaction source identity is no longer current",
            "{\"current_document_epoch\":" +
                std::to_string(current.epoch) +
                ",\"current_generation\":" +
                std::to_string(current.generation) +
                ",\"current_revision\":" +
                std::to_string(current.revision) +
                ",\"current_sha256\":" +
                JsonEscape(HashHex(current.latest_hash)) +
                ",\"expected_document_epoch\":" +
                std::to_string(source.epoch) +
                ",\"expected_generation\":" +
                std::to_string(source.generation) +
                ",\"expected_revision\":" +
                std::to_string(source.revision) +
                ",\"expected_sha256\":" + JsonEscape(HashHex(source.hash)) +
                "}");
      }
      current.natural_rebase_intent = true;
      current.natural_rebase_source.epoch = current.epoch;
      current.natural_rebase_source.generation = current.generation;
      current.natural_rebase_source.revision = current.revision;
      current.natural_rebase_source.hash = current.latest_hash;
      WriteOptions write_options;
      write_options.sync = true;
      WriteBatch arm_batch;
      if (arm_only) {
        // An operand preserves the existing source chain and makes the key
        // eligible for the real MergeHelper path when ordinary writes later
        // cause an SST job. It neither changes the business Revision nor
        // flushes/starts a job; a later Patch invalidates this intent.
        arm_batch.Merge(document_cf_, *target_key,
                        EncodeOperand(std::vector<Patch>{}, true));
      } else {
        arm_batch.Put(document_cf_, *target_key, EncodeState(current));
      }
      if (arm_only) {
        // Same durable batch as the source-bound intent. The existing source
        // CAS, Patch invalidation, snapshot/pin gates and VersionEdit install
        // remain authoritative. No Python, network, GPU or timing forecast is
        // consulted by FullMergeForCompaction.
        const std::string plan_key = "maintenance_plan:" +
            HashHex(Sha256(*target_key)) + ":" + *qualified_plan_hash;
        arm_batch.Put(owner_cf_, plan_key,
            "{\"plan_sha256\":" + JsonEscape(*qualified_plan_hash) +
            ",\"source\":" + StateIdentityJson(IdentityOf(current), false) + "}");
      }
      status = db_->Write(write_options, &arm_batch);
      if (!status.ok()) return StatusError(status, "arm natural rebase");
      IncrementWrite();
      AddTrace(runtime_,
               "{\"event\":\"NATURAL_REBASE_ARMED\",\"key_base64\":" +
                   JsonEscape(Base64Encode(*target_key)) +
                   ",\"policy_patch_bytes\":" +
                   std::to_string(current.policy_patch_bytes) +
                   ",\"revision\":" + std::to_string(current.revision) +
                   "}");
      call = std::make_shared<CompactionCallState>(*target_key, source);
      if (arm_only) {
        AddTrace(runtime_, "{\"event\":\"QUALIFIED_PLAN_ARMED\",\"key_base64\":" +
            JsonEscape(Base64Encode(*target_key)) + ",\"plan_sha256\":" +
            JsonEscape(*qualified_plan_hash) + ",\"source\":" +
            StateIdentityJson(IdentityOf(current), false) + "}");
        // Intentionally no Flush, CompactRange or WaitForCompact.
        // A later actual automatic Job must select this exact source itself.
        return Ok("{\"generation_changed\":false,\"plan_sha256\":" +
            JsonEscape(*qualified_plan_hash) + ",\"source\":" +
            StateIdentityJson(IdentityOf(current), false) +
            ",\"status\":\"ARMED_NOT_EXECUTED\",\"triggered_job\":false}");
      }
    }
    uint64_t jobs_before = 0;
    uint64_t published_before = 0;
    {
      // Publish the attribution window while the representation gate still
      // excludes CompactionJob::Begin.  Begin holds mode_mutex only around a
      // non-blocking gate try, so this order cannot form a wait cycle.
      std::lock_guard<std::mutex> mode_lock(runtime_->compaction_mode_mutex);
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      jobs_before = runtime_->trace.jobs_seen_lifetime;
      published_before = runtime_->trace.published_lifetime;
      runtime_->integrated_call = call;
    }
    if (arm_gate.owns_lock()) arm_gate.unlock();
    const char* pause_after_gate_unlock = std::getenv(
        "REVKV_NATIVE_TEST_ONLY_PAUSE_AFTER_COMPACT_GATE_UNLOCK");
    if (integrated && pause_after_gate_unlock != nullptr &&
        std::strcmp(pause_after_gate_unlock, "1") == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    FlushOptions flush_options;
    flush_options.wait = true;
    status = db_->Flush(flush_options, document_cf_);
    if (status.ok() && integrated) {
      WriteOptions write_options;
      write_options.sync = true;
      WriteBatch trigger_batch;
      trigger_batch.Merge(document_cf_, *target_key,
                          EncodeOperand(std::vector<Patch>{}));
      status = db_->Write(write_options, &trigger_batch);
      if (status.ok()) {
        IncrementWrite();
        status = db_->Flush(flush_options, document_cf_);
      }
      if (status.ok()) {
        WaitForCompactOptions wait_options;
        wait_options.timeout = std::chrono::seconds(30);
        status = db_->WaitForCompact(wait_options);
      }
    } else if (status.ok()) {
      CompactRangeOptions options;
      options.exclusive_manual_compaction = true;
      options.change_level = false;
      options.bottommost_level_compaction =
          BottommostLevelCompaction::kForce;
      options.max_subcompactions = 1;
      if (target_key.has_value()) {
        std::string range_end = *target_key;
        range_end.push_back('\0');
        Slice begin(*target_key);
        Slice end(range_end);
        status = db_->CompactRange(options, document_cf_, &begin, &end);
      } else {
        status = db_->CompactRange(options, document_cf_, nullptr, nullptr);
      }
    }

    uint64_t jobs_after = 0;
    uint64_t published_after = 0;
    {
      std::unique_lock<std::mutex> mode_lock(runtime_->compaction_mode_mutex);
      runtime_->integrated_call.reset();
      runtime_->compaction_mode_cv.wait(mode_lock, [this] {
        return runtime_->active_integrated_jobs == 0;
      });
      std::lock_guard<std::mutex> trace_lock(runtime_->trace.mutex);
      jobs_after = runtime_->trace.jobs_seen_lifetime;
      published_after = runtime_->trace.published_lifetime;
    }

    if (!status.ok()) return StatusError(status, "compact");
    const char* crash_after_install =
        std::getenv("REVKV_NATIVE_TEST_ONLY_CRASH_AFTER_NATURAL_INSTALL");
    if (integrated && call != nullptr &&
        call->published.load(std::memory_order_relaxed) > 0 &&
        crash_after_install != nullptr &&
        std::strcmp(crash_after_install, "1") == 0) {
      std::_Exit(86);
    }
    if (integrated) {
      result = RecoverPublicationLocked(*target_key);
      if (result.status != REVKV_NATIVE_OK) return result;
    }
    const uint64_t jobs =
        call == nullptr
            ? jobs_after - jobs_before
            : call->jobs_seen.load(std::memory_order_relaxed);
    const uint64_t published =
        call == nullptr
            ? published_after - published_before
            : call->published.load(std::memory_order_relaxed);
    const uint64_t eligible_jobs =
        call == nullptr
            ? 0
            : call->eligible_jobs.load(std::memory_order_relaxed);
    const uint64_t attempted_chains =
        call == nullptr
            ? 0
            : call->attempted_chains.load(std::memory_order_relaxed);
    const uint64_t materialized =
        call == nullptr ? 0 : call->materialized.load(std::memory_order_relaxed);
    const uint64_t failed =
        call == nullptr ? 0 : call->failed.load(std::memory_order_relaxed);
    std::string keep_reasons = "{";
    if (call != nullptr) {
      std::lock_guard<std::mutex> keep_lock(call->keep_mutex);
      size_t index = 0;
      for (const auto& entry : call->keep_reasons) {
        if (index++ != 0) keep_reasons.push_back(',');
        keep_reasons += JsonEscape(entry.first) + ":" +
                        std::to_string(entry.second);
      }
    }
    keep_reasons.push_back('}');
    const std::string source_identity =
        call == nullptr
            ? "null"
            : "{\"document_epoch\":" + std::to_string(source.epoch) +
                  ",\"generation\":" + std::to_string(source.generation) +
                  ",\"revision\":" + std::to_string(source.revision) +
                  ",\"sha256\":" + JsonEscape(HashHex(source.hash)) + "}";
    const std::string rebase =
        "{\"attempted\":" +
        std::string(attempted_chains != 0 ? "true" : "false") +
        ",\"attempted_chains\":" + std::to_string(attempted_chains) +
        ",\"eligible\":" +
        std::string(eligible_jobs != 0 ? "true" : "false") +
        ",\"eligible_jobs\":" + std::to_string(eligible_jobs) +
        ",\"failed\":" + std::to_string(failed) +
        ",\"keep_reasons\":" + keep_reasons +
        ",\"materialized\":" + std::to_string(materialized) +
        ",\"published\":" + std::to_string(published) +
        ",\"requested\":" +
        std::string(integrated ? "true" : "false") +
        ",\"source_identity\":" + source_identity + "}";
    return Ok("{\"counter_semantics\":\"call_window_delta\",\"integrated\":" +
              std::string(integrated ? "true" : "false") +
              ",\"jobs_seen\":" + std::to_string(jobs) +
              ",\"jobs_seen_total\":" + std::to_string(jobs_after) +
              ",\"operation\":\"compact\",\"published\":" +
              std::to_string(published) +
              ",\"published_total\":" + std::to_string(published_after) +
              ",\"rebase\":" + rebase +
              ",\"scope\":\"" +
              std::string(target_key.has_value() ? "document"
                                                 : "column_family") +
              "\",\"trigger\":" +
              JsonEscape(integrated ? "NATURAL_FLUSH" : "MANUAL_PHYSICAL") +
              "}");
  }

  NativeResult LedgerApply(const JsonObject& request) {
    std::string kind;
    NativeResult result = request.RequireString("kind", &kind);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (kind != "owner" && kind != "outbox") {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_LEDGER_KIND",
                   "ledger kind must be owner or outbox");
    }
    std::string record_id;
    result = request.RequireString("record_id", &record_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string record_json;
    result = request.RequireString("record_json", &record_json);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (record_id.empty() || record_id.size() > 256 ||
        record_id.find('\0') != std::string::npos) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_LEDGER_RECORD_ID",
                   "record_id must be bounded non-empty NUL-free text");
    }
    if (!BoundedJsonObject(record_json)) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_LEDGER_RECORD",
                   "record_json must be one bounded UTF-8 JSON object");
    }

    std::lock_guard<std::mutex> lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    // If a job installed after the caller's read, acknowledge it first.
    // Its new sequence must conflict with the caller's stale CAS.
    result = RecoverPendingPublicationsLocked();
    if (result.status != REVKV_NATIVE_OK) return result;
    std::string encoded_sequence;
    Status status =
        db_->Get(ReadOptions(), owner_cf_, kOwnerSequenceKey, &encoded_sequence);
    uint64_t sequence = 0;
    if (!status.IsNotFound()) {
      if (!status.ok()) return StatusError(status, "ledger sequence read");
      if (!DecodeSequence(encoded_sequence, &sequence)) {
        return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_SEQUENCE_CORRUPTION",
                     "native owner sequence is malformed");
      }
    }

    uint64_t expected_sequence = 0;
    result = request.RequireUint("expected_sequence", &expected_sequence);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (expected_sequence != sequence) {
      return Error(REVKV_NATIVE_CONFLICT, "LEDGER_SEQUENCE_CONFLICT",
                   "native owner ledger sequence changed",
                   "{\"current_sequence\":" + std::to_string(sequence) +
                       ",\"expected_sequence\":" +
                       std::to_string(expected_sequence) + "}");
    }
    if (sequence == std::numeric_limits<uint64_t>::max()) {
      return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_SEQUENCE_EXHAUSTED",
                   "native owner ledger sequence cannot advance");
    }
    ++sequence;
    WriteBatch batch;
    batch.Put(owner_cf_, kOwnerSequenceKey, std::to_string(sequence));
    const char* prefix =
        kind == "owner" ? kOwnerRecordPrefix : kOutboxRecordPrefix;
    batch.Put(owner_cf_, std::string(prefix) + record_id, record_json);
    const size_t authority_batch_bytes = batch.GetDataSize();
    const uint32_t authority_operations = batch.Count();
    result = MaintainOwnerIndex(&batch, sequence - 1, kind, record_id, record_json);
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    OwnerIndexCrash("BEFORE_APPLY");
    status = db_->Write(options, &batch);
    if (!status.ok()) return StatusError(status, "ledger apply");
    OwnerIndexCrash("AFTER_APPLY");
    IncrementWrite();
    return Ok("{\"authority\":\"ROCKSDB_COLUMN_FAMILY\",\"index_batch_bytes\":" +
              std::to_string(batch.GetDataSize() - authority_batch_bytes) +
              ",\"index_operations\":" + std::to_string(batch.Count() - authority_operations) + ",\"kind\":" +
              JsonEscape(kind) + ",\"record_id\":" + JsonEscape(record_id) +
              ",\"schema\":\"revkv.native.ledger-apply.v2\",\"sequence\":" +
              std::to_string(sequence) + ",\"write_batch_bytes\":" + std::to_string(batch.GetDataSize()) + "}");
  }

  NativeResult LedgerOwnerIndex(const JsonObject& request) {
    std::string mode;
    NativeResult result = request.RequireString("mode", &mode);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::unique_lock<std::mutex> lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    PublicationWork work;
    result = RecoverPendingPublicationsLocked(&work);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (mode == "qualify") return QualifyOwnerIndex(request);
    if (mode != "lookup" && mode != "generation" && mode != "pending_outbox")
      return Error(REVKV_NATIVE_INVALID_ARGUMENT,
          "OWNER_INDEX_MODE", "unsupported owner index operation");
    const std::vector<std::string>* descriptors = nullptr;
    result = request.RequireStringList("scopes", &descriptors);
    if (result.status != REVKV_NATIVE_OK) return result;
    bool latest_only = false;
    result = request.OptionalBool("latest_only", false, &latest_only);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::vector<std::string> scopes;
    for (const std::string& descriptor : *descriptors) {
      JsonObject fields;
      std::string scope;
      if (JsonObject::ParseRecord(descriptor, &fields).status != REVKV_NATIVE_OK ||
          !(mode == "generation" ? OwnerGenerationScope(fields, &scope) : OwnerIndexScope(fields, &scope)))
        return Error(REVKV_NATIVE_INVALID_ARGUMENT,
              "OWNER_INDEX_SCOPE", "invalid complete artifact scope");
      scopes.push_back(scope);
    }
    if ((mode == "generation" && scopes.size() != 1) ||
        (mode == "pending_outbox" && !scopes.empty()))
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "OWNER_INDEX_SCOPE", "invalid related lookup scope count");
    const ROCKSDB_NAMESPACE::Snapshot* snapshot = db_->GetSnapshot();
    if (snapshot == nullptr) return Error(REVKV_NATIVE_INTERNAL,
        "SNAPSHOT_FAILED", "no owner index snapshot");
    struct Guard {
      DB* db; const ROCKSDB_NAMESPACE::Snapshot* snapshot;
      ~Guard() { db->ReleaseSnapshot(snapshot); }
    } guard{db_, snapshot};
    const bool checked = owner_index_checked_;
    lock.unlock();
    gate.unlock();
    ReadOptions options;
    options.snapshot = snapshot;
    uint64_t sequence = 0;
    result = ReadLedgerSequence(options, &sequence);
    if (result.status != REVKV_NATIVE_OK) return result;
    bool qualified = false;
    result = OwnerIndexQualified(options, sequence, &qualified);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!checked || !qualified) return Ok("{\"available\":false,"
        "\"reason\":\"UNQUALIFIED_OR_SEQUENCE_CHANGED\"}");
    if (mode != "lookup") return ReadRelatedIndex(options, sequence, mode,
        scopes.empty() ? "" : scopes[0]);
    size_t entries = 0, gets = 0;
    std::string groups = "[";
    for (size_t n = 0; n < scopes.size(); ++n) {
      const std::string& scope = scopes[n];
      const std::string prefix = "IX1:A:" + scope + ":";
      std::string high;
      Status status = db_->Get(options, owner_cf_, "IX1:H:" + scope, &high);
      if (!status.ok() && !status.IsNotFound()) return StatusError(status, "index high water");
      const bool absent = status.IsNotFound();
      std::vector<std::pair<std::string, std::string>> selected;
      std::unique_ptr<Iterator> iterator(db_->NewIterator(options, owner_cf_));
      iterator->Seek(prefix);
      if (absent) {
        if (iterator->Valid() && iterator->key().starts_with(prefix))
          return OwnerIndexCorruption("high water missing with candidate entries");
      } else if (high.size() <= 8) {
        return OwnerIndexCorruption("malformed high water");
      } else if (latest_only) {
        const std::string id = high.substr(8);
        std::string entry;
        status = db_->Get(options, owner_cf_, prefix + id, &entry);
        if (!status.ok() || entry != high) return OwnerIndexCorruption("high water entry missing");
        selected.emplace_back(id, high);
      } else {
        std::string maximum;
        for (; iterator->Valid() && iterator->key().starts_with(prefix); iterator->Next()) {
          const std::string id = iterator->key().ToString().substr(prefix.size());
          const std::string value = iterator->value().ToString();
          selected.emplace_back(id, value);
          if (value > maximum) maximum = value;
          if (selected.size() > kOwnerIndexBuildRows)
            return OwnerIndexCorruption("artifact response row limit");
        }
        if (maximum != high) return OwnerIndexCorruption("candidate/high water mismatch");
      }
      if (!iterator->status().ok()) return StatusError(iterator->status(), "owner index iterate");
      if (n) groups += ',';
      std::string group_rows = "[";
      uint64_t high_incarnation = 0;
      for (size_t i = 0; i < selected.size(); ++i) {
        const auto& entry = selected[i];
        ++entries;
        std::string record;
        status = db_->Get(options, owner_cf_, std::string(kOwnerRecordPrefix) + entry.first, &record);
        ++gets;
        if (!status.ok()) return OwnerIndexCorruption("indexed authority row missing/unreadable");
        OwnerIndexIdentity identity;
        if (!OwnerIndexRecord(entry.first, record, &identity) || identity.scope != scope ||
            identity.value() != entry.second)
          return OwnerIndexCorruption("indexed authority identity mismatch");
        high_incarnation = std::max(high_incarnation, identity.incarnation);
        if (i) group_rows += ',';
        group_rows += "{\"record_id\":" + JsonEscape(entry.first) +
                  ",\"record_json\":" + JsonEscape(record) + "}";
        if (groups.size() + group_rows.size() > 112ULL * 1024 * 1024)
          return OwnerIndexCorruption("owner index response byte limit");
      }
      groups += "{\"high_water\":" + std::to_string(high_incarnation) +
          ",\"records\":" + group_rows + "],\"scope\":" + JsonEscape(scope) + "}";
    }
    groups += ']';
    IncrementRead();
    return Ok("{\"authority_gets\":" + std::to_string(gets) +
        ",\"available\":true,\"database_id\":" + JsonEscape(database_id_) +
        ",\"groups\":" + groups +
        ",\"historical_scan\":false,\"index_entries\":" + std::to_string(entries) +
        ",\"publication_full_scan\":" + (work.full_scan ? "true" : "false") +
        ",\"schema\":\"revkv.native.owner-index.v1\",\"sequence\":" + std::to_string(sequence) + "}");
  }

  NativeResult LedgerGet(const JsonObject& request) {
    std::string kind;
    NativeResult result = request.RequireString("kind", &kind);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (kind != "owner" && kind != "outbox") {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_LEDGER_KIND",
                   "ledger kind must be owner or outbox");
    }
    const std::vector<std::string>* ids = nullptr;
    result = request.RequireStringList("record_ids", &ids);
    if (result.status != REVKV_NATIVE_OK) return result;
    std::set<std::string> unique;
    for (const std::string& id : *ids) {
      if (id.empty() || id.size() > 256 || id.find('\0') != std::string::npos ||
          !unique.insert(id).second) {
        return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_LEDGER_RECORD_ID",
                     "ledger keys must be unique bounded non-empty text");
      }
    }
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    PublicationWork work;
    result = RecoverPendingPublicationsLocked(&work);
    if (result.status != REVKV_NATIVE_OK) return result;
    write_lock.unlock();
    const ROCKSDB_NAMESPACE::Snapshot* snapshot = db_->GetSnapshot();
    if (snapshot == nullptr) {
      return Error(REVKV_NATIVE_INTERNAL, "SNAPSHOT_FAILED",
                   "RocksDB did not create a ledger snapshot");
    }
    struct SnapshotGuard {
      DB* db;
      const ROCKSDB_NAMESPACE::Snapshot* snapshot;
      ~SnapshotGuard() { db->ReleaseSnapshot(snapshot); }
    } guard{db_, snapshot};
    // The gate is needed through snapshot acquisition, not immutable point
    // reads themselves. Releasing it here avoids delaying background jobs.
    gate.unlock();
    ReadOptions options;
    options.snapshot = snapshot;
    uint64_t sequence = 0;
    result = ReadLedgerSequence(options, &sequence);
    if (result.status != REVKV_NATIVE_OK) return result;
    const char* prefix =
        kind == "owner" ? kOwnerRecordPrefix : kOutboxRecordPrefix;
    std::string rows = "[";
    size_t found = 0;
    for (size_t i = 0; i < ids->size(); ++i) {
      const std::string& id = (*ids)[i];
      if (i != 0) rows.push_back(',');
      std::string record;
      Status status = db_->Get(options, owner_cf_, std::string(prefix) + id,
                               &record);
      if (status.IsNotFound()) {
        rows.append("null");
        continue;
      }
      if (!status.ok()) return StatusError(status, "ledger record get");
      if (!BoundedJsonObject(record)) {
        return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_RECORD_CORRUPTION",
                     "native owner ledger contains an invalid record",
                     "{\"record_id\":" + JsonEscape(id) + "}");
      }
      rows.append("{\"record_id\":");
      rows.append(JsonEscape(id));
      rows.append(",\"record_json\":");
      rows.append(JsonEscape(record));
      rows.push_back('}');
      if (rows.size() > 112ULL * 1024 * 1024) {
        return Error(REVKV_NATIVE_INVALID_ARGUMENT, "LEDGER_GET_TOO_LARGE",
                     "ledger point response exceeds its byte limit");
      }
      ++found;
    }
    rows.push_back(']');
    IncrementRead();
    return Ok("{\"database_id\":" + JsonEscape(database_id_) +
              ",\"kind\":" + JsonEscape(kind) +
              ",\"point_keys\":" + std::to_string(ids->size()) +
              ",\"publication_full_scan\":" +
              (work.full_scan ? "true" : "false") +
              ",\"publication_scan_values\":" +
              std::to_string(work.scanned_values) +
              ",\"publication_target_reads\":" +
              std::to_string(work.target_reads) +
              ",\"records\":" + rows +
              ",\"returned_rows\":" + std::to_string(found) +
              ",\"schema\":\"revkv.native.ledger-get.v1\",\"sequence\":" +
              std::to_string(sequence) + "}");
  }

  NativeResult LedgerSnapshot(const JsonObject& request) {
    bool audit_publications = false;
    NativeResult input =
        request.OptionalBool("audit_publications", false, &audit_publications);
    if (input.status != REVKV_NATIVE_OK) return input;
    bool outbox_only = false;
    input = request.OptionalBool("outbox_only", false, &outbox_only);
    if (input.status != REVKV_NATIVE_OK) return input;
    // A natural CompactionJob publishes the new representation atomically in
    // its SST/manifest job.  The owner ledger lives in a separate column
    // family, so acknowledge any installed publications before taking the
    // ledger snapshot.  Take write_mutex_ before the shared representation
    // gate: Compact can hold write_mutex_ while a RocksDB job needs the
    // exclusive gate, so the inverse order would form a three-party cycle.
    std::unique_lock<std::mutex> write_lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    NativeResult recovery = audit_publications ? RecoverAllPublicationsLocked()
                                              : RecoverPendingPublicationsLocked();
    if (recovery.status != REVKV_NATIVE_OK) return recovery;
    // Keep the shared gate through RocksDB snapshot acquisition/iteration so
    // the ledger's linearization point cannot fall after an unacknowledged
    // natural install.  Releasing write_mutex_ first prevents lock inversion:
    // Compact may wait for this gate, but this reader no longer waits for it.
    write_lock.unlock();
    const ROCKSDB_NAMESPACE::Snapshot* snapshot = db_->GetSnapshot();
    if (snapshot == nullptr) {
      return Error(REVKV_NATIVE_INTERNAL, "SNAPSHOT_FAILED",
                   "RocksDB did not create a ledger snapshot");
    }
    struct SnapshotGuard {
      DB* db;
      const ROCKSDB_NAMESPACE::Snapshot* snapshot;
      ~SnapshotGuard() { db->ReleaseSnapshot(snapshot); }
    } guard{db_, snapshot};
    ReadOptions options;
    options.snapshot = snapshot;
    std::string encoded_sequence;
    Status status =
        db_->Get(options, owner_cf_, kOwnerSequenceKey, &encoded_sequence);
    uint64_t sequence = 0;
    if (!status.IsNotFound()) {
      if (!status.ok()) return StatusError(status, "ledger sequence snapshot");
      if (!DecodeSequence(encoded_sequence, &sequence)) {
        return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_SEQUENCE_CORRUPTION",
                     "native owner sequence is malformed");
      }
    }
    auto collect = [&](const char* prefix, std::string* output) -> NativeResult {
      output->assign("[");
      std::unique_ptr<Iterator> iterator(db_->NewIterator(options, owner_cf_));
      const Slice prefix_slice(prefix);
      iterator->Seek(prefix_slice);
      bool first = true;
      while (iterator->Valid() && iterator->key().starts_with(prefix_slice)) {
        const std::string record = iterator->value().ToString();
        if (!BoundedJsonObject(record)) {
          return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_RECORD_CORRUPTION",
                       "native owner ledger contains an invalid record",
                       "{\"key_base64\":" +
                           JsonEscape(Base64Encode(iterator->key().ToString())) +
                           "}");
        }
        if (!first) output->push_back(',');
        first = false;
        const std::string key = iterator->key().ToString();
        const std::string record_id = key.substr(prefix_slice.size());
        output->append("{\"record_id\":");
        output->append(JsonEscape(record_id));
        output->append(",\"record_json\":");
        output->append(JsonEscape(record));
        output->push_back('}');
        iterator->Next();
      }
      status = iterator->status();
      if (!status.ok()) return StatusError(status, "ledger iterate");
      output->push_back(']');
      return Ok("{}");
    };
    std::string owners = "[]";
    if (!outbox_only) {
      NativeResult result = collect(kOwnerRecordPrefix, &owners);
      if (result.status != REVKV_NATIVE_OK) return result;
    }
    std::string outbox;
    NativeResult result = collect(kOutboxRecordPrefix, &outbox);
    if (result.status != REVKV_NATIVE_OK) return result;
    IncrementRead();
    return Ok("{\"authority\":\"ROCKSDB_COLUMN_FAMILY\","
              "\"column_family\":\"revkv_owner_ledger_v2\",\"outbox\":" +
              outbox + ",\"owners\":" + owners +
              ",\"schema\":\"revkv.native.owner-ledger.v2\",\"sequence\":" +
              std::to_string(sequence) + "}");
  }

  NativeResult Snapshot(const JsonObject& request) {
    std::optional<std::string> tenant;
    std::optional<std::string> document;
    NativeResult result = request.OptionalString("tenant_id", &tenant);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = request.OptionalString("doc_id", &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (tenant.has_value() != document.has_value()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INCOMPLETE_IDENTITY",
                   "tenant_id and doc_id must be supplied together");
    }
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    runtime_->pins.fetch_add(1, std::memory_order_acq_rel);
    struct PinGuard {
      std::shared_ptr<RuntimeState> runtime;
      ~PinGuard() { runtime->pins.fetch_sub(1, std::memory_order_acq_rel); }
    } pin{runtime_};
    const ROCKSDB_NAMESPACE::Snapshot* snapshot = db_->GetSnapshot();
    if (snapshot == nullptr) {
      return Error(REVKV_NATIVE_INTERNAL, "SNAPSHOT_FAILED",
                   "RocksDB did not create a snapshot");
    }
    std::string state_json = "null";
    NativeResult snapshot_result = Ok("{}");
    if (tenant.has_value()) {
      ReadOptions options;
      options.snapshot = snapshot;
      std::string encoded;
      Status status = db_->Get(options, document_cf_,
                               DocumentKey(*tenant, *document), &encoded);
      IncrementRead();
      if (!status.ok()) {
        snapshot_result = StatusError(status, "snapshot get");
      } else {
        DocumentState state;
        if (!DecodeState(encoded, &state)) {
          snapshot_result = Error(REVKV_NATIVE_CORRUPTION,
                                  "DOCUMENT_CORRUPTION",
                                  "snapshot value is not a RevKV state");
        } else {
          state_json = "{\"document_epoch\":" + std::to_string(state.epoch) +
                       ",\"generation\":" +
                       std::to_string(state.generation) +
                       ",\"revision\":" +
                       std::to_string(state.revision) + "}";
        }
      }
    }
    db_->ReleaseSnapshot(snapshot);
    if (snapshot_result.status != REVKV_NATIVE_OK) return snapshot_result;
    return Ok("{\"operation\":\"snapshot\",\"released\":true,\"state\":" +
              state_json + "}");
  }

  NativeResult Trace(bool clear) {
    std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
    TraceState& trace = runtime_->trace;
    std::string events = "[";
    for (size_t i = 0; i < trace.events.size(); ++i) {
      if (i != 0) events.push_back(',');
      events += trace.events[i];
    }
    events.push_back(']');
    std::string json =
        "{\"candidates\":" + std::to_string(trace.candidates) +
        ",\"cpu_rebases\":" + std::to_string(trace.cpu_rebases) +
        ",\"db_merge_calls\":" + std::to_string(trace.db_merge_calls) +
        ",\"dbimpl_read_calls\":" +
        std::to_string(trace.dbimpl_read_calls) +
        ",\"dbimpl_write_calls\":" +
        std::to_string(trace.dbimpl_write_calls) +
        ",\"diagnostic_runtime\":{\"semantic_rebase_disabled\":" +
        std::string(runtime_->test_only_disable_natural_rebase ? "true"
                                                               : "false") +
        ",\"source\":\"OPEN_ENVIRONMENT\",\"test_only\":true}" +
        ",\"events\":" + events +
        ",\"failed\":" + std::to_string(trace.failed) +
        ",\"jobs_seen\":" + std::to_string(trace.jobs_seen) +
        ",\"keeps\":" + std::to_string(trace.keeps) +
        ",\"materialized\":" + std::to_string(trace.materialized) +
        ",\"native_authority\":true" +
        ",\"projection_bundle_calls\":" +
        std::to_string(trace.projection_bundle_calls) +
        ",\"projection_bundle_decode_ns\":" +
        std::to_string(trace.projection_bundle_decode_ns) +
        ",\"projection_bundle_overlay_ns\":" +
        std::to_string(trace.projection_bundle_overlay_ns) +
        ",\"projection_bundle_patch_chain_replays\":" +
        std::to_string(trace.projection_bundle_patch_chain_replays) +
        ",\"projection_bundle_patch_steps\":" +
        std::to_string(trace.projection_bundle_patch_steps) +
        ",\"projection_bundle_replay_ns\":" +
        std::to_string(trace.projection_bundle_replay_ns) +
        ",\"projection_bundle_state_decodes\":" +
        std::to_string(trace.projection_bundle_state_decodes) +
        ",\"projection_ordered_json_builds\":" +
        std::to_string(trace.projection_ordered_json_builds) +
        ",\"projection_ordered_patch_serializations\":" +
        std::to_string(trace.projection_ordered_patch_serializations) +
        ",\"published\":" + std::to_string(trace.published) +
        ",\"schema\":\"revkv.native.trace.v1\"}";
    if (clear) {
      trace.events.clear();
      trace.jobs_seen = trace.candidates = trace.keeps = trace.materialized = 0;
      trace.published = trace.failed = trace.db_merge_calls = 0;
      trace.dbimpl_read_calls = trace.dbimpl_write_calls = 0;
      trace.cpu_rebases = 0;
      trace.projection_bundle_calls = 0;
      trace.projection_bundle_state_decodes = 0;
      trace.projection_bundle_patch_chain_replays = 0;
      trace.projection_bundle_patch_steps = 0;
      trace.projection_bundle_decode_ns = 0;
      trace.projection_bundle_replay_ns = 0;
      trace.projection_bundle_overlay_ns = 0;
      trace.projection_ordered_json_builds = 0;
      trace.projection_ordered_patch_serializations = 0;
    }
    return Ok(std::move(json));
  }

  NativeResult MutationReplayLookup(const JsonObject& request) {
    std::string tenant;
    std::string document;
    NativeResult result = RequireIdentity(request, &tenant, &document);
    if (result.status != REVKV_NATIVE_OK) return result;
    uint64_t document_epoch = 0;
    result = request.RequireUint("document_epoch", &document_epoch);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (document_epoch == 0) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_DOCUMENT_EPOCH",
                   "document_epoch must be positive");
    }
    std::string request_id;
    result = request.RequireString("request_id", &request_id);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (request_id.empty()) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "EMPTY_REQUEST_ID",
                   "request_id must be non-empty");
    }
    std::lock_guard<std::mutex> lock(write_mutex_);
    MutationReplay replay;
    bool found = false;
    result = LoadMutationReplay(DocumentKey(tenant, document), document_epoch,
                                request_id, &replay, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    return Ok(found ? MutationReplayJson(replay) : "{\"found\":false}");
  }

 private:
  DocumentEngine(std::string path, std::string database_id, DB* db,
                 ColumnFamilyHandle* default_cf,
                 ColumnFamilyHandle* document_cf,
                 ColumnFamilyHandle* owner_cf,
                 ColumnFamilyHandle* format_guard_cf,
                 std::shared_ptr<RuntimeState> runtime,
                 std::shared_ptr<DocumentMergeOperator> merge_operator)
      : path_(std::move(path)),
        database_id_(std::move(database_id)),
        db_(db),
        default_cf_(default_cf),
        document_cf_(document_cf),
        owner_cf_(owner_cf),
        format_guard_cf_(format_guard_cf),
        runtime_(std::move(runtime)),
        merge_operator_(std::move(merge_operator)) {}

  NativeResult EnsureFormatGuard() {
    const std::string key(kFormatGuardKey, sizeof(kFormatGuardKey) - 1);
    std::string encoded;
    Status status = db_->Get(ReadOptions(), format_guard_cf_, key, &encoded);
    bool publish_current = status.IsNotFound();
    bool migrate_legacy_put_history = status.IsNotFound();
    if (!publish_current && !status.ok()) {
      return StatusError(status, "format guard read");
    }
    if (!publish_current) {
      FormatGuard guard;
      if (!DecodeFormatGuard(Slice(encoded), &guard)) {
        return Error(REVKV_NATIVE_CORRUPTION, "FORMAT_GUARD_CORRUPTION",
                     "native document format guard is malformed");
      }
      if (guard.schema_version > kFormatGuardSchemaVersion ||
          guard.minimum_reader_operand_version > kPatchOperandVersion ||
          guard.writer_version > kWriterVersion) {
        return Error(
            REVKV_NATIVE_UNSUPPORTED, "FORWARD_FORMAT_UNSUPPORTED",
            "database requires a newer RevKV native reader/writer",
            "{\"current_reader_operand_version\":" +
                std::to_string(kPatchOperandVersion) +
                ",\"current_writer_version\":" +
                std::to_string(kWriterVersion) +
                ",\"required_reader_operand_version\":" +
                std::to_string(guard.minimum_reader_operand_version) +
                ",\"required_writer_version\":" +
                std::to_string(guard.writer_version) + "}");
      }
      if (guard.schema_version != kFormatGuardSchemaVersion ||
          guard.minimum_reader_operand_version == 0 ||
          guard.writer_version == 0 ||
          guard.minimum_reader_operand_version > guard.writer_version) {
        return Error(REVKV_NATIVE_CORRUPTION, "FORMAT_GUARD_CORRUPTION",
                     "native document format guard has invalid versions");
      }
      publish_current =
          guard.minimum_reader_operand_version < kPatchOperandVersion ||
          guard.writer_version < kWriterVersion;
      migrate_legacy_put_history = guard.writer_version < kWriterVersion;
    }
    if (publish_current) {
      WriteBatch migration_and_guard;
      if (migrate_legacy_put_history) {
        NativeResult migration =
            MigrateLegacyPutHistory(&migration_and_guard);
        if (migration.status != REVKV_NATIVE_OK) return migration;
        const char* crash_before_commit = std::getenv(
            "REVKV_NATIVE_TEST_ONLY_CRASH_BEFORE_LEGACY_PUT_MIGRATION_COMMIT");
        if (crash_before_commit != nullptr &&
            std::string(crash_before_commit) == "1") {
          std::_Exit(87);
        }
      }
      migration_and_guard.Put(format_guard_cf_, key, EncodeFormatGuard());
      WriteOptions options;
      options.sync = true;
      status = db_->Write(options, &migration_and_guard);
      if (!status.ok()) return StatusError(status, "format guard publish");
    }
    return Ok("{\"forward_only\":true,"
              "\"minimum_reader_operand_version\":" +
              std::to_string(kPatchOperandVersion) +
              ",\"schema_version\":" +
              std::to_string(kFormatGuardSchemaVersion) +
              ",\"writer_version\":" + std::to_string(kWriterVersion) +
              "}");
  }

  NativeResult MigrateLegacyPutHistory(WriteBatch* migration_and_guard) {
    std::unique_ptr<Iterator> iterator(
        db_->NewIterator(ReadOptions(), document_cf_));
    for (iterator->SeekToFirst(); iterator->Valid(); iterator->Next()) {
      const std::string key = iterator->key().ToString();
      DocumentState state;
      if (!DecodeState(iterator->value(), &state)) {
        return Error(REVKV_NATIVE_CORRUPTION,
                     "LEGACY_PUT_MIGRATION_CORRUPTION",
                     "legacy document state cannot be decoded during the "
                     "writer-format migration");
      }
      const bool pristine_put =
          !state.deleted && state.epoch >= 1 && state.revision == 1 &&
          state.generation == 1 && state.base_revision == 1 &&
          state.patches.empty() && !state.last_request_id.empty();
      if (pristine_put) {
        const Hash materialized_hash = Sha256(state.base);
        if (materialized_hash != state.latest_hash) {
          return Error(REVKV_NATIVE_CORRUPTION,
                       "LEGACY_PUT_MIGRATION_HASH_MISMATCH",
                       "pristine legacy Put bytes do not match the persisted "
                       "document hash");
        }
        MutationReplay replay;
        replay.operation = MutationOperation::kPut;
        replay.document_epoch = state.epoch;
        replay.document_key = key;
        replay.request_id = state.last_request_id;
        replay.request_digest = PutRequestDigest(key, state.base);
        replay.target = IdentityOf(state);

        MutationReplay put_record;
        MutationReplay epoch_record;
        bool put_found = false;
        bool epoch_found = false;
        NativeResult result = LoadPutMutationReplay(
            key, replay.request_id, &put_record, &put_found);
        if (result.status != REVKV_NATIVE_OK) return result;
        result = LoadMutationReplay(key, replay.document_epoch,
                                    replay.request_id, &epoch_record,
                                    &epoch_found);
        if (result.status != REVKV_NATIVE_OK) return result;
        if (put_found != epoch_found) {
          return Error(REVKV_NATIVE_CORRUPTION,
                       "LEGACY_PUT_MIGRATION_PARTIAL_REPLAY",
                       "legacy Put replay indexes are not an atomic pair");
        }
        if (put_found &&
            (put_record.request_digest != replay.request_digest ||
             put_record.document_epoch != replay.document_epoch ||
             put_record.target.epoch != replay.target.epoch ||
             put_record.target.generation != replay.target.generation ||
             put_record.target.revision != replay.target.revision ||
             put_record.target.hash != replay.target.hash ||
             put_record.target_deleted ||
             epoch_record.operation != MutationOperation::kPut ||
             epoch_record.request_digest != replay.request_digest ||
             epoch_record.target.epoch != replay.target.epoch ||
             epoch_record.target.generation != replay.target.generation ||
             epoch_record.target.revision != replay.target.revision ||
             epoch_record.target.hash != replay.target.hash ||
             epoch_record.target_deleted)) {
          return Error(REVKV_NATIVE_CORRUPTION,
                       "LEGACY_PUT_MIGRATION_REPLAY_CONFLICT",
                       "existing replay rows disagree with the inferable "
                       "legacy Put binding");
        }
        AppendMutationReplay(migration_and_guard, replay);
      }

      // Only epoch-1 pristine state retains enough v3 information to prove
      // that no older Put request ID was overwritten.  Every other legacy
      // history is document-wide quarantined: exact inferred current retries
      // may still use P:, but a row-miss Put cannot silently create a new
      // epoch after Delete.
      if (!pristine_put || state.epoch != 1) {
        bool quarantine_found = false;
        NativeResult result =
            LoadLegacyPutQuarantine(key, &quarantine_found);
        if (result.status != REVKV_NATIVE_OK) return result;
        (void)quarantine_found;
        migration_and_guard->Put(
            owner_cf_, LegacyPutQuarantineKey(key),
            std::string(kLegacyPutQuarantineMagic,
                        sizeof(kLegacyPutQuarantineMagic) - 1));
      }
    }
    if (!iterator->status().ok()) {
      return StatusError(iterator->status(), "legacy document scan");
    }
    return Ok("{}");
  }

  NativeResult AppendMutationOutbox(WriteBatch* batch,
                                    const std::string& outbox_id,
                                    const std::string& outbox_json) {
    std::string encoded_sequence;
    Status status =
        db_->Get(ReadOptions(), owner_cf_, kOwnerSequenceKey, &encoded_sequence);
    uint64_t sequence = 0;
    if (!status.IsNotFound()) {
      if (!status.ok()) return StatusError(status, "mutation ledger sequence read");
      if (!DecodeSequence(encoded_sequence, &sequence)) {
        return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_SEQUENCE_CORRUPTION",
                     "native owner sequence is malformed");
      }
    }
    if (sequence == std::numeric_limits<uint64_t>::max()) {
      return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_SEQUENCE_EXHAUSTED",
                   "native owner ledger sequence cannot advance");
    }
    ++sequence;
    batch->Put(owner_cf_, kOwnerSequenceKey, std::to_string(sequence));
    batch->Put(owner_cf_, std::string(kOutboxRecordPrefix) + outbox_id,
               outbox_json);
    return MaintainOwnerIndex(batch, sequence - 1, "outbox", outbox_id, outbox_json);
  }

  NativeResult LoadMutationReplay(const std::string& key,
                                  uint64_t document_epoch,
                                  const std::string& request_id,
                                  MutationReplay* replay, bool* found) {
    const std::string replay_key =
        MutationReplayKey(key, document_epoch, request_id);
    std::string encoded;
    Status status = db_->Get(ReadOptions(), owner_cf_, replay_key, &encoded);
    if (status.IsNotFound()) {
      *found = false;
      return Ok("{}");
    }
    if (!status.ok()) return StatusError(status, "mutation replay read");
    if (!DecodeMutationReplay(Slice(encoded), replay) ||
        replay->document_key != key ||
        replay->document_epoch != document_epoch ||
        replay->request_id != request_id) {
      return Error(REVKV_NATIVE_CORRUPTION, "MUTATION_REPLAY_CORRUPTION",
                   "durable mutation replay record is malformed or misplaced",
                   "{\"record_key\":" + JsonEscape(replay_key) + "}");
    }
    *found = true;
    return Ok("{}");
  }

  NativeResult LoadPutMutationReplay(const std::string& key,
                                     const std::string& request_id,
                                     MutationReplay* replay, bool* found) {
    const std::string replay_key = PutMutationReplayKey(key, request_id);
    std::string encoded;
    Status status = db_->Get(ReadOptions(), owner_cf_, replay_key, &encoded);
    if (status.IsNotFound()) {
      *found = false;
      return Ok("{}");
    }
    if (!status.ok()) return StatusError(status, "put mutation replay read");
    if (!DecodeMutationReplay(Slice(encoded), replay) ||
        replay->operation != MutationOperation::kPut ||
        replay->document_key != key || replay->request_id != request_id) {
      return Error(REVKV_NATIVE_CORRUPTION, "MUTATION_REPLAY_CORRUPTION",
                   "durable document-wide Put replay record is malformed or "
                   "misplaced",
                   "{\"record_key\":" + JsonEscape(replay_key) + "}");
    }
    *found = true;
    return Ok("{}");
  }

  NativeResult LoadLegacyPutQuarantine(const std::string& key,
                                       bool* found) {
    const std::string quarantine_key = LegacyPutQuarantineKey(key);
    std::string encoded;
    Status status =
        db_->Get(ReadOptions(), owner_cf_, quarantine_key, &encoded);
    if (status.IsNotFound()) {
      *found = false;
      return Ok("{}");
    }
    if (!status.ok()) {
      return StatusError(status, "legacy Put quarantine read");
    }
    if (encoded != std::string(kLegacyPutQuarantineMagic,
                               sizeof(kLegacyPutQuarantineMagic) - 1)) {
      return Error(REVKV_NATIVE_CORRUPTION,
                   "LEGACY_PUT_QUARANTINE_CORRUPTION",
                   "legacy Put quarantine marker is malformed",
                   "{\"record_key\":" + JsonEscape(quarantine_key) + "}");
    }
    *found = true;
    return Ok("{}");
  }

  NativeResult CheckMutationReplay(const std::string& key,
                                   uint64_t document_epoch,
                                   const std::string& request_id,
                                   MutationOperation operation,
                                   const Hash& request_digest,
                                   const std::string& tenant,
                                   const std::string& document,
                                   bool* handled) {
    MutationReplay replay;
    bool found = false;
    NativeResult result = LoadMutationReplay(
        key, document_epoch, request_id, &replay, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found) {
      *handled = false;
      return Ok("{}");
    }
    *handled = true;
    if (replay.operation != operation ||
        replay.request_digest != request_digest) {
      return Error(
          REVKV_NATIVE_CONFLICT, "MUTATION_IDEMPOTENCY_CONFLICT",
          "request_id is already bound to a different mutation payload",
          "{\"bound_operation\":" +
              JsonEscape(MutationOperationName(replay.operation)) +
              ",\"document_epoch\":" +
              std::to_string(document_epoch) + ",\"request_id\":" +
              JsonEscape(request_id) + "}");
    }
    return Ok(MutationJson(replay, tenant, document, true));
  }

  NativeResult CheckPutMutationReplay(const std::string& key,
                                      const std::string& request_id,
                                      const Hash& request_digest,
                                      const std::string& tenant,
                                      const std::string& document,
                                      bool* handled) {
    MutationReplay replay;
    bool found = false;
    NativeResult result =
        LoadPutMutationReplay(key, request_id, &replay, &found);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found) {
      *handled = false;
      return Ok("{}");
    }
    *handled = true;
    if (replay.request_digest != request_digest) {
      return Error(
          REVKV_NATIVE_CONFLICT, "MUTATION_IDEMPOTENCY_CONFLICT",
          "Put request_id is permanently bound to a different document "
          "payload",
          "{\"bound_operation\":\"put\",\"document_epoch\":" +
              std::to_string(replay.document_epoch) + ",\"request_id\":" +
              JsonEscape(request_id) + "}");
    }
    return Ok(MutationJson(replay, tenant, document, true));
  }

  void AppendMutationReplay(WriteBatch* batch,
                            const MutationReplay& replay) {
    const std::string encoded = EncodeMutationReplay(replay);
    batch->Put(owner_cf_,
               MutationReplayKey(replay.document_key,
                                 replay.document_epoch, replay.request_id),
               encoded);
    if (replay.operation == MutationOperation::kPut) {
      batch->Put(owner_cf_,
                 PutMutationReplayKey(replay.document_key, replay.request_id),
                 encoded);
    }
  }

  NativeResult RecoverPublicationLocked(
      const std::string& key, DocumentState* recovered_state = nullptr,
      bool* recovered_found = nullptr, uint64_t* decode_ns = nullptr) {
    DocumentState state;
    bool found = false;
    NativeResult result = LoadRaw(key, &state, &found, decode_ns);
    if (recovered_found != nullptr) *recovered_found = found;
    if (result.status != REVKV_NATIVE_OK) return result;
    if (!found || !state.rebase_publication_pending) {
      // An installed job may have produced a superseded version of this key.
      // The gated read of the current value, not the set, is authoritative.
      runtime_->pending_publications.erase(key);
      if (found && recovered_state != nullptr) *recovered_state = state;
      return result;
    }
    std::string tenant;
    std::string document;
    if (!DecodeDocumentKey(Slice(key), &tenant, &document)) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_KEY_CORRUPTION",
                   "pending publication has an invalid document key");
    }
    DocumentState source;
    source.epoch = state.rebase_publication_source.epoch;
    source.generation = state.rebase_publication_source.generation;
    source.revision = state.rebase_publication_source.revision;
    source.base_revision = source.revision;
    source.latest_hash = state.rebase_publication_source.hash;
    const std::string request_id =
        "natural-rebase:" + std::to_string(source.epoch) + ":" +
        std::to_string(source.generation) + ":" +
        std::to_string(source.revision) + ":" + HashHex(source.latest_hash);
    const std::string outbox_id =
        MutationOutboxId(key, "natural_rebase", request_id, state);
    DocumentState acknowledged = state;
    acknowledged.rebase_publication_pending = false;
    acknowledged.rebase_publication_source = StateIdentity{};
    WriteBatch batch;
    batch.Put(document_cf_, key, EncodeState(acknowledged));
    result = AppendMutationOutbox(
        &batch, outbox_id,
        MutationOutboxJson(outbox_id, "natural_rebase", tenant, document,
                           request_id, &source, state));
    if (result.status != REVKV_NATIVE_OK) return result;
    WriteOptions options;
    options.sync = true;
    Status status = db_->Write(options, &batch);
    if (!status.ok()) {
      return StatusError(status, "recover compaction publication");
    }
    const char* crash_after_ack =
        std::getenv("REVKV_NATIVE_TEST_ONLY_CRASH_AFTER_PUBLICATION_ACK");
    if (crash_after_ack != nullptr && std::strcmp(crash_after_ack, "1") == 0) {
      std::_Exit(88);
    }
    runtime_->pending_publications.erase(key);
    if (recovered_state != nullptr) *recovered_state = acknowledged;
    IncrementWrite();
    AddTrace(runtime_,
             "{\"event\":\"PUBLICATION_OUTBOX_RECOVERED\",\"key_base64\":" +
                 JsonEscape(Base64Encode(key)) + ",\"outbox_id\":" +
                 JsonEscape(outbox_id) + "}");
    return Ok("{}");
  }

  NativeResult RecoverPendingPublicationsLocked(PublicationWork* work = nullptr) {
    if (runtime_->publication_full_scan_required) {
      return RecoverAllPublicationsLocked(work);
    }
    while (!runtime_->pending_publications.empty()) {
      // Recovery erases its entry only after the persisted marker is cleared.
      const std::string key = *runtime_->pending_publications.begin();
      if (work != nullptr) ++work->target_reads;
      NativeResult result = RecoverPublicationLocked(key);
      if (result.status != REVKV_NATIVE_OK) return result;
    }
    return Ok("{}");
  }

  NativeResult RecoverAllPublicationsLocked(PublicationWork* work = nullptr) {
    if (work != nullptr) work->full_scan = true;
    ReadOptions options;
    std::unique_ptr<Iterator> iterator(db_->NewIterator(options, document_cf_));
    std::vector<std::string> pending;
    for (iterator->SeekToFirst(); iterator->Valid(); iterator->Next()) {
      if (IsFormatGuardKey(iterator->key())) continue;
      if (work != nullptr) ++work->scanned_values;
      DocumentState state;
      if (!DecodeState(iterator->value(), &state)) {
        return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION",
                     "cannot scan document state for publication recovery",
                     "{\"key_base64\":" +
                         JsonEscape(Base64Encode(iterator->key().ToString())) +
                         "}");
      }
      if (state.rebase_publication_pending) {
        pending.push_back(iterator->key().ToString());
      }
    }
    Status status = iterator->status();
    if (!status.ok()) return StatusError(status, "publication recovery scan");
    for (const std::string& key : pending) {
      if (work != nullptr) ++work->target_reads;
      NativeResult result = RecoverPublicationLocked(key);
      if (result.status != REVKV_NATIVE_OK) return result;
    }
    runtime_->pending_publications.clear();
    return Ok("{\"recovered\":" + std::to_string(pending.size()) + "}");
  }

  NativeResult ReadLedgerSequence(const ReadOptions& options, uint64_t* sequence) {
    std::string encoded;
    Status status = db_->Get(options, owner_cf_, kOwnerSequenceKey, &encoded);
    if (status.IsNotFound()) {
      *sequence = 0;
    } else if (!status.ok()) {
      return StatusError(status, "ledger sequence read");
    } else if (!DecodeSequence(encoded, sequence)) {
      return Error(REVKV_NATIVE_CORRUPTION, "LEDGER_SEQUENCE_CORRUPTION",
                   "native owner sequence is malformed");
    }
    return Ok("{}");
  }

  static NativeResult OwnerIndexCorruption(const std::string& reason) {
    return Error(REVKV_NATIVE_CORRUPTION, "OWNER_INDEX_CORRUPTION", reason);
  }

  NativeResult ReadRelatedIndex(const ReadOptions& options, uint64_t sequence,
                                const std::string& mode, const std::string& scope) {
    const bool owners = mode == "generation";
    const std::string prefix = owners ? "IX1:G:" + scope + ":" : "IX1:P:";
    std::unique_ptr<Iterator> iterator(db_->NewIterator(options, owner_cf_));
    std::string rows = "[";
    size_t found = 0;
    uint64_t released = 0;
    if (!owners) {
      std::string count;
      Status status = db_->Get(options, owner_cf_, "IX1:C:released", &count);
      if (!status.ok() || !DecodeSequence(count, &released))
        return OwnerIndexCorruption("missing/corrupt released outbox count");
    }
    for (iterator->Seek(prefix); iterator->Valid() && iterator->key().starts_with(prefix); iterator->Next()) {
      const std::string id = iterator->key().ToString().substr(prefix.size());
      std::string record;
      Status status = db_->Get(options, owner_cf_, std::string(owners ? kOwnerRecordPrefix : kOutboxRecordPrefix) + id, &record);
      if (!status.ok()) return OwnerIndexCorruption("related authority row missing/unreadable");
      if (owners) {
        OwnerIndexIdentity identity;
        if (!OwnerIndexRecord(id, record, &identity) || identity.generation_scope != scope ||
            iterator->value() != Slice(identity.value()))
          return OwnerIndexCorruption("related generation identity mismatch");
      } else {
        bool terminal = false;
        if (!OwnerIndexOutbox(id, record, &terminal) || terminal || iterator->value() != Slice(id))
          return OwnerIndexCorruption("pending outbox index mismatch");
      }
      if (found++) rows += ',';
      rows += "{\"record_id\":" + JsonEscape(id) + ",\"record_json\":" + JsonEscape(record) + "}";
      if (found > kOwnerIndexBuildRows || rows.size() > 112ULL * 1024 * 1024)
        return OwnerIndexCorruption("related index response bound exceeded");
    }
    if (!iterator->status().ok()) return StatusError(iterator->status(), "related index iterate");
    rows += ']';
    IncrementRead();
    return Ok("{\"authority_gets\":" + std::to_string(found) +
        ",\"available\":true,\"database_id\":" + JsonEscape(database_id_) +
        ",\"historical_scan\":false,\"kind\":" + JsonEscape(mode) +
        ",\"records\":" + rows + ",\"released_count\":" + std::to_string(released) +
        ",\"schema\":\"revkv.native.related-index.v1\",\"sequence\":" + std::to_string(sequence) + "}");
  }

  static void OwnerIndexCrash(const char* phase) {
    const char* selected = std::getenv("REVKV_NATIVE_TEST_ONLY_OWNER_INDEX_CRASH");
    if (selected != nullptr && std::strcmp(selected, phase) == 0) std::_Exit(88);
  }

  NativeResult OwnerIndexQualified(const ReadOptions& options, uint64_t sequence,
                                   bool* qualified) {
    std::string marker;
    Status status = db_->Get(options, owner_cf_, kOwnerIndexQualified, &marker);
    if (!status.ok() && !status.IsNotFound()) return StatusError(status, "owner index marker");
    *qualified = status.ok() && marker == std::to_string(sequence);
    return Ok("{}");
  }

  NativeResult MaintainOwnerIndex(WriteBatch* batch, uint64_t previous_sequence,
                                  const std::string& kind, const std::string& id,
                                  const std::string& record) {
    bool qualified = false;
    NativeResult result = OwnerIndexQualified(ReadOptions(), previous_sequence, &qualified);
    if (result.status != REVKV_NATIVE_OK || !qualified) return result;
    if (kind == "owner") {
      OwnerIndexIdentity identity, old_identity;
      std::string old;
      Status status = db_->Get(ReadOptions(), owner_cf_, std::string(kOwnerRecordPrefix) + id, &old);
      if (!status.ok() && !status.IsNotFound()) return StatusError(status, "owner index old row");
      if (!OwnerIndexRecord(id, record, &identity) ||
          (status.ok() && (!OwnerIndexRecord(id, old, &old_identity) ||
                          old_identity.scope != identity.scope ||
                          old_identity.incarnation != identity.incarnation))) {
        // Preserve the old opaque ledger API's semantics. Invalid/rebound rows
        // invalidate ALL index reads; authoritative Python validation fails closed.
        batch->Delete(owner_cf_, kOwnerIndexQualified);
        return Ok("{}");
      }
      if (status.IsNotFound()) {
        std::string high;
        status = db_->Get(ReadOptions(), owner_cf_, identity.high(), &high);
        if (!status.ok() && !status.IsNotFound()) return StatusError(status, "owner index high read");
        const std::string value = identity.value();
        batch->Put(owner_cf_, identity.entry(), value);
        batch->Put(owner_cf_, identity.generation_entry(), value);
        if (status.IsNotFound() || high < value) batch->Put(owner_cf_, identity.high(), value);
      }
    } else {
      bool released = false, was_released = false;
      std::string old;
      Status status = db_->Get(ReadOptions(), owner_cf_, std::string(kOutboxRecordPrefix) + id, &old);
      if (!status.ok() && !status.IsNotFound()) return StatusError(status, "indexed outbox old read");
      const bool existed = status.ok();
      if (!OwnerIndexOutbox(id, record, &released) || (existed && !OwnerIndexOutbox(id, old, &was_released))) {
        batch->Delete(owner_cf_, kOwnerIndexQualified);
        return Ok("{}");
      }
      if (!existed || released != was_released) {
        if (released) batch->Delete(owner_cf_, "IX1:P:" + id);
        else batch->Put(owner_cf_, "IX1:P:" + id, id);
      }
      if (released != was_released) {
        std::string count;
        uint64_t value = 0;
        status = db_->Get(ReadOptions(), owner_cf_, "IX1:C:released", &count);
        if (!status.ok() || !DecodeSequence(count, &value) ||
            (released && value == std::numeric_limits<uint64_t>::max()) || (!released && !value))
          return OwnerIndexCorruption("outbox count cannot advance");
        batch->Put(owner_cf_, "IX1:C:released", std::to_string(released ? value + 1 : value - 1));
      }
    }
    batch->Put(owner_cf_, kOwnerIndexQualified, std::to_string(previous_sequence + 1));
    return Ok("{}");
  }

  NativeResult QualifyOwnerIndex(const JsonObject& request) {
    uint64_t expected = 0, sequence = 0;
    NativeResult result = request.RequireUint("expected_sequence", &expected);
    if (result.status != REVKV_NATIVE_OK) return result;
    result = ReadLedgerSequence(ReadOptions(), &sequence);
    if (result.status != REVKV_NATIVE_OK) return result;
    if (sequence != expected) return Error(REVKV_NATIVE_CONFLICT,
        "LEDGER_SEQUENCE_CONFLICT", "owner index qualification raced a writer");
    owner_index_checked_ = false;
    std::map<std::string, std::string> desired;
    size_t owners = 0, bytes = 0;
    std::unique_ptr<Iterator> iterator(db_->NewIterator(ReadOptions(), owner_cf_));
    for (iterator->Seek(kOwnerRecordPrefix);
         iterator->Valid() && iterator->key().starts_with(kOwnerRecordPrefix);
         iterator->Next()) {
      ++owners;
      bytes += iterator->value().size();
      if (owners > kOwnerIndexBuildRows || bytes > kOwnerIndexBuildBytes)
        return Ok("{\"available\":false,\"reason\":\"BUILD_LIMIT_FULL_SCAN_FALLBACK\"}");
      OwnerIndexIdentity identity;
      if (!OwnerIndexRecord(iterator->key().ToString().substr(2), iterator->value().ToString(), &identity))
        return Ok("{\"available\":false,\"reason\":\"UNINDEXABLE_AUTHORITY_FULL_SCAN_FALLBACK\"}");
      const std::string value = identity.value();
      desired[identity.entry()] = value;
      desired[identity.generation_entry()] = value;
      auto& high = desired[identity.high()];
      if (high < value) high = value;
    }
    if (!iterator->status().ok()) return StatusError(iterator->status(), "index build authority scan");
    size_t outboxes = 0;
    uint64_t released_count = 0;
    for (iterator->Seek(kOutboxRecordPrefix);
         iterator->Valid() && iterator->key().starts_with(kOutboxRecordPrefix); iterator->Next()) {
      ++outboxes;
      bytes += iterator->value().size();
      if (owners + outboxes > kOwnerIndexBuildRows || bytes > kOwnerIndexBuildBytes)
        return Ok("{\"available\":false,\"reason\":\"BUILD_LIMIT_FULL_SCAN_FALLBACK\"}");
      const std::string id = iterator->key().ToString().substr(2);
      bool released = false;
      if (!OwnerIndexOutbox(id, iterator->value().ToString(), &released))
        return Ok("{\"available\":false,\"reason\":\"UNINDEXABLE_OUTBOX_FULL_SCAN_FALLBACK\"}");
      if (released) ++released_count;
      else desired["IX1:P:" + id] = id;
    }
    if (!iterator->status().ok()) return StatusError(iterator->status(), "index build outbox scan");
    desired["IX1:C:released"] = std::to_string(released_count);
    desired[kOwnerIndexQualified] = std::to_string(sequence);
    WriteBatch batch;
    size_t existing_keys = 0, changed_keys = 0, index_bytes = 0;
    std::set<std::string> present;
    for (iterator->Seek(kOwnerIndexPrefix);
         iterator->Valid() && iterator->key().starts_with(kOwnerIndexPrefix);
         iterator->Next()) {
      const std::string key = iterator->key().ToString();
      if (++existing_keys > 3 * kOwnerIndexBuildRows + 2)
        return OwnerIndexCorruption("index audit row bound exceeded");
      auto entry = desired.find(key);
      if (entry == desired.end()) { batch.Delete(owner_cf_, key); ++changed_keys; }
      else {
        present.insert(key);
        if (iterator->value() != Slice(entry->second)) {
          batch.Put(owner_cf_, key, entry->second); ++changed_keys;
        }
      }
    }
    if (!iterator->status().ok()) return StatusError(iterator->status(), "index qualification scan");
    for (const auto& entry : desired) {
      index_bytes += entry.first.size() + entry.second.size();
      if (!present.count(entry.first)) {
        batch.Put(owner_cf_, entry.first, entry.second); ++changed_keys;
      }
    }
    if (batch.GetDataSize() > kOwnerIndexBuildBytes)
      return Ok("{\"available\":false,\"reason\":\"BUILD_BATCH_LIMIT_FULL_SCAN_FALLBACK\"}");
    if (changed_keys) {
      WriteOptions options; options.sync = true;
      OwnerIndexCrash("BEFORE_QUALIFY");
      Status status = db_->Write(options, &batch);
      if (!status.ok()) return StatusError(status, "owner index qualify");
      OwnerIndexCrash("AFTER_QUALIFY");
      IncrementWrite();
    }
    owner_index_checked_ = true;
    return Ok("{\"authority_bytes\":" + std::to_string(bytes) +
        ",\"authority_rows\":" + std::to_string(owners) +
        ",\"available\":true,\"changed_keys\":" + std::to_string(changed_keys) +
        ",\"historical_scan\":true" +
        ",\"index_keys\":" + std::to_string(desired.size()) +
        ",\"index_logical_bytes\":" + std::to_string(index_bytes) +
        ",\"outbox_rows\":" + std::to_string(outboxes) +
        ",\"schema\":\"revkv.native.owner-index-qualification.v1\",\"sequence\":" + std::to_string(sequence) +
        ",\"write_batch_bytes\":" + std::to_string(changed_keys ? batch.GetDataSize() : 0) + "}");
  }

  NativeResult RecoverAllPublications() {
    std::unique_lock<std::mutex> lock(write_mutex_);
    std::shared_lock<std::shared_mutex> gate(runtime_->representation_gate);
    return RecoverAllPublicationsLocked();
  }

  NativeResult LoadRaw(const std::string& key, DocumentState* state,
                       bool* found, uint64_t* decode_ns = nullptr) {
    std::string encoded;
    Status status = db_->Get(ReadOptions(), document_cf_, key, &encoded);
    IncrementRead();
    if (status.IsNotFound()) {
      *found = false;
      return Ok("{}");
    }
    if (!status.ok()) return StatusError(status, "get");
    const auto decode_start = std::chrono::steady_clock::now();
    const bool decoded = DecodeState(encoded, state);
    const auto decode_end = std::chrono::steady_clock::now();
    if (decode_ns != nullptr) {
      *decode_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(decode_end -
                                                               decode_start)
              .count());
    }
    if (!decoded) {
      return Error(REVKV_NATIVE_CORRUPTION, "DOCUMENT_CORRUPTION",
                   "stored value is not a valid RevKV document state");
    }
    *found = true;
    return Ok("{}");
  }

  NativeResult RejectActiveInferenceLease() const {
    const uint64_t active = runtime_->pins.load(std::memory_order_acquire);
    if (active == 0) return Ok("{}");
    return Error(REVKV_NATIVE_BUSY, "INFERENCE_LEASE_ACTIVE",
                 "document mutation is fenced by an active inference lease",
                 "{\"active_leases\":" + std::to_string(active) + "}");
  }

  void IncrementRead() {
    std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
    ++runtime_->trace.dbimpl_read_calls;
  }

  void IncrementWrite() {
    std::lock_guard<std::mutex> lock(runtime_->trace.mutex);
    ++runtime_->trace.dbimpl_write_calls;
  }

  std::string path_;
  std::string database_id_;
  DB* db_;
  ColumnFamilyHandle* default_cf_;
  ColumnFamilyHandle* document_cf_;
  ColumnFamilyHandle* owner_cf_;
  ColumnFamilyHandle* format_guard_cf_;
  std::shared_ptr<RuntimeState> runtime_;
  std::shared_ptr<DocumentMergeOperator> merge_operator_;
  std::mutex write_mutex_;
  bool owner_index_checked_ = false;  // guarded by write_mutex_; qualified on every open
};

}  // namespace
}  // namespace revkv
}  // namespace ROCKSDB_NAMESPACE

struct RevKVNativeHandle {
  std::unique_ptr<ROCKSDB_NAMESPACE::revkv::DocumentEngine> engine;
};

namespace {

using ROCKSDB_NAMESPACE::revkv::DocumentEngine;
using ROCKSDB_NAMESPACE::revkv::Error;
using ROCKSDB_NAMESPACE::revkv::JsonObject;
using ROCKSDB_NAMESPACE::revkv::NativeResult;
using ROCKSDB_NAMESPACE::revkv::Ok;
using ROCKSDB_NAMESPACE::revkv::ParseRequest;

int ExportResult(NativeResult result, RevKVNativeBuffer* output) {
  if (output == nullptr) return REVKV_NATIVE_INVALID_ARGUMENT;
  output->data = nullptr;
  output->len = 0;
  if (result.json.empty()) {
    result = Error(REVKV_NATIVE_INTERNAL, "EMPTY_RESPONSE",
                   "native response unexpectedly had no JSON");
  }
  void* bytes = std::malloc(result.json.size());
  if (bytes == nullptr) {
    static constexpr char kOom[] =
        "{\"code\":\"OUT_OF_MEMORY\",\"details\":{},\"message\":\"native response allocation failed\"}";
    bytes = std::malloc(sizeof(kOom) - 1);
    if (bytes == nullptr) return REVKV_NATIVE_INTERNAL;
    std::memcpy(bytes, kOom, sizeof(kOom) - 1);
    output->data = static_cast<uint8_t*>(bytes);
    output->len = sizeof(kOom) - 1;
    return REVKV_NATIVE_INTERNAL;
  }
  std::memcpy(bytes, result.json.data(), result.json.size());
  output->data = static_cast<uint8_t*>(bytes);
  output->len = result.json.size();
  return result.status;
}

template <typename Function>
int Guard(RevKVNativeBuffer* output, Function&& function) noexcept {
  try {
    return ExportResult(function(), output);
  } catch (const std::bad_alloc&) {
    return ExportResult(
        Error(REVKV_NATIVE_INTERNAL, "OUT_OF_MEMORY", "native allocation failed"),
        output);
  } catch (const std::exception& exception) {
    return ExportResult(Error(REVKV_NATIVE_INTERNAL, "NATIVE_EXCEPTION",
                              "native operation raised an exception",
                              "{\"what\":" +
                                  ROCKSDB_NAMESPACE::revkv::JsonEscape(
                                      exception.what()) +
                                  "}"),
                        output);
  } catch (...) {
    return ExportResult(Error(REVKV_NATIVE_INTERNAL, "NATIVE_EXCEPTION",
                              "native operation raised an unknown exception"),
                        output);
  }
}

template <typename Function>
int HandleOperation(RevKVNativeHandle* handle, const uint8_t* request,
                    size_t request_len, RevKVNativeBuffer* output,
                    const char* operation, Function&& function) noexcept {
  return Guard(output, [&]() -> NativeResult {
    if (handle == nullptr || handle->engine == nullptr) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_HANDLE",
                   "native handle is null or closed");
    }
    JsonObject parsed;
    NativeResult result =
        ParseRequest(request, request_len, operation, &parsed);
    if (result.status != REVKV_NATIVE_OK) return result;
    return function(*handle->engine, parsed);
  });
}

}  // namespace

extern "C" {

int revkv_native_build_identity(RevKVNativeBuffer* result) {
  return Guard(result, [] {
    return Ok(
        "{\"abi_version\":1,\"build_id\":\"rocksdb-410c5623+patch-"
        REVKV_NATIVE_PATCH_SHA256
        "\",\"engine\":\"revkv-modified-rocksdb\",\"native_authority\":true,"
        "\"patch_sha256\":\"" REVKV_NATIVE_PATCH_SHA256
        "\",\"python_fallback\":false,"
        "\"schema\":\"revkv.native.build-identity.v1\","
        "\"source_bound_arm_only\":true,"
        "\"upstream_sha\":\"410c5623195ecbe4699b9b5a5f622c7325cec6fe\"}");
  });
}

int revkv_native_open(const uint8_t* request, size_t request_len,
                      RevKVNativeHandle** handle,
                      RevKVNativeBuffer* result) {
  return Guard(result, [&] {
    if (handle == nullptr) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "NULL_HANDLE_OUTPUT",
                   "handle output pointer is null");
    }
    *handle = nullptr;
    JsonObject parsed;
    NativeResult parsed_result = JsonObject::Parse(request, request_len, &parsed);
    if (parsed_result.status != REVKV_NATIVE_OK) return parsed_result;
    std::string schema;
    parsed_result = parsed.RequireString("schema", &schema);
    if (parsed_result.status != REVKV_NATIVE_OK) return parsed_result;
    if (schema != "revkv.native.open.v1") {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "SCHEMA_MISMATCH",
                   "open schema is not supported");
    }
    std::string path;
    parsed_result = parsed.RequireString("database_path", &path);
    if (parsed_result.status != REVKV_NATIVE_OK) return parsed_result;
    bool create = true;
    parsed_result = parsed.OptionalBool("create_if_missing", true, &create);
    if (parsed_result.status != REVKV_NATIVE_OK) return parsed_result;
    std::unique_ptr<DocumentEngine> engine;
    NativeResult opened = DocumentEngine::Open(path, create, &engine);
    if (opened.status != REVKV_NATIVE_OK) return opened;
    std::unique_ptr<RevKVNativeHandle> owned(new RevKVNativeHandle);
    owned->engine = std::move(engine);
    *handle = owned.release();
    return opened;
  });
}

int revkv_native_close(RevKVNativeHandle* handle, RevKVNativeBuffer* result) {
  return Guard(result, [&] {
    if (handle == nullptr) {
      return Error(REVKV_NATIVE_INVALID_ARGUMENT, "INVALID_HANDLE",
                   "native handle is null");
    }
    delete handle;
    return Ok("{\"closed\":true,\"idempotent\":false}");
  });
}

int revkv_native_put(RevKVNativeHandle* handle, const uint8_t* request,
                     size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "put",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.Put(parsed);
                         });
}

int revkv_native_patch(RevKVNativeHandle* handle, const uint8_t* request,
                       size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "patch",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.PatchDocument(parsed);
                         });
}

int revkv_native_patch_multi(RevKVNativeHandle* handle,
                             const uint8_t* request, size_t request_len,
                             RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "patch_multi",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.PatchDocumentMulti(parsed);
      });
}

int revkv_native_mutation_replay(RevKVNativeHandle* handle,
                                 const uint8_t* request, size_t request_len,
                                 RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "mutation_replay",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.MutationReplayLookup(parsed);
      });
}

int revkv_native_get_latest(RevKVNativeHandle* handle, const uint8_t* request,
                            size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "get_latest",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.GetLatest(parsed);
                         });
}

int revkv_native_get_inference_view(RevKVNativeHandle* handle,
                                    const uint8_t* request,
                                    size_t request_len,
                                    RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "get_inference_view",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.GetInferenceView(parsed);
      });
}

int revkv_native_get_policy_metadata(RevKVNativeHandle* handle,
                                     const uint8_t* request,
                                     size_t request_len,
                                     RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "get_policy_metadata",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.GetPolicyMetadata(parsed);
      });
}

int revkv_native_get_projection_bundle(RevKVNativeHandle* handle,
                                       const uint8_t* request,
                                       size_t request_len,
                                       RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "get_projection_bundle",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.GetProjectionBundle(parsed);
      });
}

int revkv_native_begin_inference(RevKVNativeHandle* handle,
                                 const uint8_t* request,
                                 size_t request_len,
                                 RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "begin_inference",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.BeginInference(parsed);
      });
}

int revkv_native_end_inference(RevKVNativeHandle* handle,
                               const uint8_t* request, size_t request_len,
                               RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "end_inference",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.EndInference(parsed);
      });
}

int revkv_native_rebase(RevKVNativeHandle* handle, const uint8_t* request,
                        size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "rebase",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.Rebase(parsed);
                         });
}

int revkv_native_delete(RevKVNativeHandle* handle, const uint8_t* request,
                        size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "delete",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.DeleteDocument(parsed);
                         });
}

int revkv_native_compact(RevKVNativeHandle* handle, const uint8_t* request,
                         size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "compact",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.Compact(parsed);
                         });
}

int revkv_native_snapshot(RevKVNativeHandle* handle, const uint8_t* request,
                          size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "snapshot",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.Snapshot(parsed);
                         });
}

int revkv_native_trace(RevKVNativeHandle* handle, const uint8_t* request,
                       size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "trace",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           bool clear = false;
                           NativeResult status =
                               parsed.OptionalBool("clear", false, &clear);
                           if (status.status != REVKV_NATIVE_OK) return status;
                           return engine.Trace(clear);
                         });
}

int revkv_native_ledger_apply(RevKVNativeHandle* handle,
                              const uint8_t* request, size_t request_len,
                              RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "ledger_apply",
                         [](DocumentEngine& engine, const JsonObject& parsed) {
                           return engine.LedgerApply(parsed);
                         });
}

int revkv_native_ledger_snapshot(RevKVNativeHandle* handle,
                                 const uint8_t* request, size_t request_len,
                                 RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "ledger_snapshot",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.LedgerSnapshot(parsed);
      });
}

int revkv_native_ledger_get(RevKVNativeHandle* handle, const uint8_t* request,
                            size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(
      handle, request, request_len, result, "ledger_get",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.LedgerGet(parsed);
      });
}

int revkv_native_ledger_owner_index(RevKVNativeHandle* handle, const uint8_t* request,
                                  size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "ledger_owner_index",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.LedgerOwnerIndex(parsed);
      });
}

int revkv_native_ledger_owner_related(RevKVNativeHandle* handle, const uint8_t* request,
                                    size_t request_len, RevKVNativeBuffer* result) {
  return HandleOperation(handle, request, request_len, result, "ledger_owner_related",
      [](DocumentEngine& engine, const JsonObject& parsed) {
        return engine.LedgerOwnerIndex(parsed);
      });
}

void revkv_native_buffer_free(RevKVNativeBuffer* buffer) {
  if (buffer == nullptr) return;
  std::free(buffer->data);
  buffer->data = nullptr;
  buffer->len = 0;
}

}  // extern "C"
