// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

namespace mori {
namespace env {

inline const char* Get(const char* name) { return std::getenv(name); }

inline std::optional<std::string> GetString(const char* name) {
  const char* value = Get(name);
  if (value == nullptr || value[0] == '\0') return std::nullopt;
  return std::string(value);
}

namespace detail {

inline bool EqualsIgnoreCase(const char* lhs, const char* rhs) {
  while (*lhs != '\0' && *rhs != '\0') {
    if (std::tolower(static_cast<unsigned char>(*lhs)) !=
        std::tolower(static_cast<unsigned char>(*rhs))) {
      return false;
    }
    ++lhs;
    ++rhs;
  }
  return *lhs == '\0' && *rhs == '\0';
}

inline std::optional<bool> ParseBool(const char* raw) {
  if (std::strcmp(raw, "1") == 0 || EqualsIgnoreCase(raw, "true") || EqualsIgnoreCase(raw, "on") ||
      EqualsIgnoreCase(raw, "yes")) {
    return true;
  }
  if (std::strcmp(raw, "0") == 0 || EqualsIgnoreCase(raw, "false") ||
      EqualsIgnoreCase(raw, "off") || EqualsIgnoreCase(raw, "no")) {
    return false;
  }
  return std::nullopt;
}

inline std::optional<uint32_t> ParsePositiveU32(const char* raw) {
  errno = 0;
  char* end = nullptr;
  unsigned long parsed = std::strtoul(raw, &end, 10);
  if (end == raw || *end != '\0' || errno != 0 || parsed == 0 ||
      parsed > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(parsed);
}

inline std::optional<int> ParsePositiveInt(const char* raw) {
  errno = 0;
  char* end = nullptr;
  long parsed = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0' || errno != 0 || parsed <= 0 ||
      parsed > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  return static_cast<int>(parsed);
}

inline std::optional<int> ParseInt(const char* raw) {
  errno = 0;
  char* end = nullptr;
  long parsed = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0' || errno != 0 || parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  return static_cast<int>(parsed);
}

}  // namespace detail

/// Check if an environment variable is set and enabled.
/// Returns false if unset, empty, or parseable as false ("0", "false", "off", "no").
/// Returns true for values parseable as true ("1", "true", "on", "yes").
/// Unrecognized non-empty values are treated as true (i.e. set = enabled).
inline bool IsEnvVarEnabled(const char* varName) {
  const char* val = Get(varName);
  if (val == nullptr || val[0] == '\0') return false;
  auto parsed = detail::ParseBool(val);
  return parsed.value_or(true);
}

/// Read a positive int env var. Returns `defaultValue` when unset, empty, or
/// not parseable as a positive int.
inline int GetPositiveIntOr(const char* varName, int defaultValue) {
  const char* val = Get(varName);
  if (val == nullptr || val[0] == '\0') return defaultValue;
  auto parsed = detail::ParsePositiveInt(val);
  return parsed.value_or(defaultValue);
}

/// Read an int env var (any value, including 0 and negative). Returns nullopt
/// when unset, empty, or not parseable.
inline std::optional<int> GetInt(const char* varName) {
  const char* val = Get(varName);
  if (val == nullptr || val[0] == '\0') return std::nullopt;
  return detail::ParseInt(val);
}

/// This process's rank on its host as its launcher (torchrun, Open MPI, Slurm, MPICH) exports it,
/// or -1 when none does.
inline int LocalRank() {
  for (const char* name :
       {"LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID"}) {
    const std::optional<int> rank = GetInt(name);
    if (rank.has_value() && *rank >= 0) return *rank;
  }
  return -1;
}

}  // namespace env
}  // namespace mori
