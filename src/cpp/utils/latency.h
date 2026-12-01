/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file latency.h
 * @brief Wrapper for time instants and durations in TRACE.
 *
 * This file defines the latency_t class, a wrapper around int64_t
 * that provides type safety for time-related values throughout the TRACE
 * codebase. The type is signed to support representing differences between
 * time instants.
 *
 * @see latency_bindings.h For Python bindings support
 * @see yaml_wrappers.h For YAML serialization support
 */

#ifndef LATENCY_H
#define LATENCY_H

#include <spdlog/fmt/bundled/format.h>
#include <cstdint>
#include <limits>

/**
 * @brief Wrapper for time instants and durations.
 *
 * latency_t is a wrapper around int64_t that provides type safety
 * for time-related values. It is signed to support representing differences
 * between time instants.
 *
 * The class provides:
 * - Comparison operators (<=, <, >, >=, <=>)
 * - Arithmetic operators (+, -, *)
 * - Stream output support
 * - fmt library formatting support
 * - Serialization support for archives
 * - Special value handling (missing values represented as -1)
 *
 * @par Python Bindings
 * For Python interoperability, include latency_bindings.h which provides
 * transparent casting between Python int and C++ latency_t.
 *
 * @par YAML Serialization
 * For YAML serialization support, include yaml_wrappers.h which provides
 * YAML-cpp converter specializations.
 *
 * @par Example Usage
 * @code
 * latency_t start(100);
 * latency_t end(200);
 * latency_t duration = end - start;  // duration.value() == 100
 *
 * if (duration > latency_t(50)) {
 *   std::cout << "Duration: " << duration << " cycles\n";
 * }
 * @endcode
 *
 * @see latency_bindings.h
 * @see yaml_wrappers.h
 */
class latency_t {
  int64_t t;  ///< Internal time value in cycles

 public:
  /**
   * @brief Default constructor, initializes to zero.
   */
  latency_t() : t(0) {}

  /**
   * @brief Implicit constructor from int64_t.
   *
   * Allows implicit conversion from int64_t to latency_t for convenience.
   * The type is intentionally not implicitly convertible back to int64_t
   * to prevent accidental misuse.
   *
   * @param t Time value in cycles.
   */
  constexpr latency_t(int64_t t) : t(t) {}

  /**
   * @brief Get the underlying time value.
   *
   * @return The time value in cycles as int64_t.
   */
  int64_t value() const { return t; }

  /**
   * @brief Less than or equal comparison operator.
   * @param other The latency to compare against.
   * @return true if this latency is less than or equal to other.
   */
  bool operator<=(const latency_t& other) const { return t <= other.t; }

  /**
   * @brief Less than comparison operator.
   * @param other The latency to compare against.
   * @return true if this latency is less than other.
   */
  bool operator<(const latency_t& other) const { return t < other.t; }

  /**
   * @brief Greater than comparison operator.
   * @param other The latency to compare against.
   * @return true if this latency is greater than other.
   */
  bool operator>(const latency_t& other) const { return t > other.t; }

  /**
   * @brief Greater than or equal comparison operator.
   * @param other The latency to compare against.
   * @return true if this latency is greater than or equal to other.
   */
  bool operator>=(const latency_t& other) const { return t >= other.t; }

  /**
   * @brief Addition operator.
   * @param a First latency operand.
   * @param b Second latency operand.
   * @return Sum of the two latencies.
   */
  friend latency_t operator+(const latency_t& a, const latency_t& b) { return a.t + b.t; }

  /**
   * @brief Subtraction operator.
   * @param a First latency operand.
   * @param b Second latency operand.
   * @return Difference between the two latencies.
   */
  friend latency_t operator-(const latency_t& a, const latency_t& b) { return a.t - b.t; }

  /**
   * @brief Multiplication operator.
   * @param a First latency operand.
   * @param b Second latency operand.
   * @return Product of the two latencies.
   */
  friend latency_t operator*(const latency_t& a, const latency_t& b) { return a.t * b.t; }

  /**
   * @brief Three-way comparison operator (C++20).
   * @param other The latency to compare against.
   * @return std::strong_ordering result of the comparison.
   */
  std::strong_ordering operator<=>(const latency_t& other) const = default;

  /**
   * @brief Stream output operator.
   * @param os Output stream.
   * @param p Latency value to output.
   * @return Reference to the output stream.
   */
  friend std::ostream& operator<<(std::ostream& os, const latency_t& p) { return os << p.t; }

  /**
   * @brief Check if this latency represents a missing value.
   *
   * A latency value of -1 is used to represent missing or uninitialized
   * time values in the system.
   *
   * @return true if the latency is -1 (missing), false otherwise.
   */
  bool isMissing() const { return t == -1; }

  /**
   * @brief Serialize the latency value to an archive.
   *
   * Supports serialization frameworks that use the serialize() method pattern.
   *
   * @tparam Archive The archive type (e.g., cereal archive).
   * @param ar The archive to serialize to.
   */
  template <class Archive>
  void serialize(Archive& ar) {
    ar(t);
  }

  /**
   * @brief Maximum representable latency value.
   *
   * Equals std::numeric_limits<int64_t>::max().
   */
  static constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
};

namespace fmt {
/**
 * @brief fmt library formatter specialization for latency_t.
 *
 * Enables latency_t values to be formatted using the fmt library
 * (and by extension, std::format in C++20). The latency is formatted
 * as its underlying integer value.
 *
 * @par Example
 * @code
 * latency_t lat(42);
 * std::string s = fmt::format("Latency: {}", lat);  // "Latency: 42"
 * @endcode
 */
template <>
struct formatter<latency_t> : formatter<int64_t> {
  /**
   * @brief Format a latency_t value.
   *
   * @tparam FormatContext The formatting context type.
   * @param v The latency_t value to format.
   * @param ctx The format context.
   * @return Iterator to the end of the formatted output.
   */
  template <typename FormatContext>
  auto format(const latency_t& v, FormatContext& ctx) const {
    return formatter<int64_t>::format(v.value(), ctx);
  }
};
}  // namespace fmt
#endif
