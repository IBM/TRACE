/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file latency_bindings.h
 * @brief Python bindings support for latency_t type.
 *
 * This file provides pybind11 type_caster specialization for latency_t,
 * enabling transparent conversion between Python int and C++ latency_t.
 * This allows latency_t to be used seamlessly in Python bindings without
 * explicit conversion code.
 *
 * @par Usage
 * Include this header in any file that:
 * - Uses pythonObject.cast<latency_t>()
 * - Declares bindings for functions with latency_t parameters
 * - Declares bindings for functions that return latency_t
 *
 * @par Example
 * @code{.cpp}
 * #include "latency_bindings.h"
 *
 * // In Python bindings file:
 * m.def("get_latency", &get_latency);  // Returns latency_t
 * m.def("set_latency", &set_latency);  // Takes latency_t parameter
 *
 * // Python usage:
 * lat = get_latency()  # Returns Python int
 * set_latency(100)     # Accepts Python int
 * @endcode
 *
 * @see latency_t
 * @see latency.h
 */

#ifndef UTILS_LATENCY_BINDINGS_H
#define UTILS_LATENCY_BINDINGS_H

#include "forward_decl/pybind11.h"
#include "interval.h"

namespace pybind11::detail {
/**
 * @brief pybind11 type_caster specialization for latency_t.
 *
 * This template specialization enables transparent conversion between
 * Python int objects and C++ latency_t values. It allows latency_t to
 * be used directly in pybind11 function bindings without manual conversion.
 *
 * The type_caster provides bidirectional conversion:
 * - load(): Converts Python int to C++ latency_t
 * - cast(): Converts C++ latency_t to Python int
 *
 * @par Implementation Details
 * The caster delegates to pybind11's built-in int64_t caster for the
 * actual conversion, then wraps/unwraps the latency_t type. This ensures
 * consistent behavior with standard integer conversions.
 *
 * @see latency_t
 */
template <>
struct type_caster<latency_t> {
  /// @brief Internal converter for int64_t values
  using value_conv = make_caster<int64_t>;

  /// @brief Declare the type name for pybind11
  PYBIND11_TYPE_CASTER(latency_t, _("latency_t"));

  /**
   * @brief Load a Python object and convert it to latency_t.
   *
   * Attempts to convert a Python int object to a C++ latency_t value.
   * Uses pybind11's standard int64_t conversion mechanism internally.
   *
   * @param src Python object handle to convert from.
   * @param convert Whether to allow implicit conversions (e.g., float to int).
   * @return true if conversion succeeded, false otherwise.
   *
   * @par Behavior
   * - Accepts Python int objects
   * - If convert is true, may accept other numeric types
   * - Returns false if the object cannot be converted to int64_t
   */
  bool load(handle src, bool convert) {
    value_conv inner;
    if (!inner.load(src, convert))
      return false;
    value = latency_t(cast_op<int64_t>(inner));
    return true;
  }

  /**
   * @brief Cast a latency_t value to a Python object.
   *
   * Converts a C++ latency_t value to a Python int object by extracting
   * the underlying int64_t value.
   *
   * @param src The latency_t value to convert.
   * @return Python int object handle containing the latency value.
   *
   * @note The return value policy and parent handle parameters in the pybind11
   * cast signature are unnamed and unused for this primitive conversion.
   */
  static handle cast(const latency_t& src, return_value_policy, handle) { return pybind11::int_(src.value()).release(); }
};
}  // namespace pybind11::detail
#endif