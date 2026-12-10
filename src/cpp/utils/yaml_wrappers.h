/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file yaml_wrappers.h
 * @brief YAML serialization support for TRACE custom types.
 *
 * This file provides YAML-cpp converter specializations for TRACE-specific
 * types, enabling seamless serialization and deserialization of custom types
 * to and from YAML format.
 *
 * @see latency_t
 */

#ifndef YAML_WRAPPERS_H
#define YAML_WRAPPERS_H
#include <yaml-cpp/yaml.h>
#include "interval.h"

namespace YAML {
/**
 * @brief YAML converter specialization for latency_t type.
 *
 * This template specialization enables YAML-cpp to serialize and deserialize
 * latency_t objects. The latency value is stored as a scalar integer in YAML,
 * representing the underlying cycle count.
 *
 * The converter provides bidirectional conversion:
 * - encode(): Converts latency_t to YAML Node (as integer)
 * - decode(): Converts YAML Node to latency_t (from integer)
 *
 * @par Example YAML
 * @code
 * latency: 100
 * @endcode
 *
 * @see latency_t
 */
template <>
struct convert<latency_t> {
  /**
   * @brief Encodes a latency_t value to a YAML node.
   *
   * Converts the latency object to a YAML scalar node containing the
   * underlying integer cycle count.
   *
   * @param l The latency_t value to encode.
   * @return YAML Node containing the latency as a scalar integer.
   */
  static Node encode(const latency_t& l) {
    Node node;
    node = l.value();  // store as scalar integer
    return node;
  }

  /**
   * @brief Decodes a YAML node to a latency_t value.
   *
   * Attempts to parse a YAML scalar node as an integer and construct
   * a latency_t object from it.
   *
   * @param node The YAML node to decode.
   * @param out Output parameter to store the decoded latency_t value.
   * @return true if decoding succeeded, false if the node is not a scalar
   *         or cannot be parsed as an integer.
   */
  static bool decode(const Node& node, latency_t& out) {
    if (!node.IsScalar())
      return false;
    try {
      out = latency_t(node.as<int64_t>());
      return true;
    } catch (const YAML::Exception&) {
      return false;
    }
  }
};
}  // namespace YAML
#endif
