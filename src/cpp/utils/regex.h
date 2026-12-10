/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file regex.h
 * @brief Utility functions for parsing indexed names in TRACE.
 *
 * This file holds regex commands used throughout the codebase.
 */

#ifndef REGEX_H
#define REGEX_H
#include <regex>

/**
 * @brief Extract the numeric index from an indexed name string.
 *
 * Parses strings ending with `[N]` format and extracts the numeric index N.
 * This is commonly used to parse argument tags in graph operations, particularly
 * for concatenation operations where inputs are tagged as `input[0]`, `input[1]`, etc.
 *
 * The function uses regex pattern `\[(\d+)\]$` to match one or more digits
 * enclosed in square brackets at the end of the string.
 *
 * @param str The string to parse (e.g., "input[42]", "tensor[0]").
 * @return The extracted index as an integer if found, -1 if no index pattern exists.
 *
 * @par Usage Examples
 * @code
 * extract_index_if_exists("input[0]")     // Returns 0
 * extract_index_if_exists("tensor[123]")  // Returns 123
 * extract_index_if_exists("output")       // Returns -1 (no index)
 * extract_index_if_exists("name[5]extra") // Returns -1 (index not at end)
 * @endcode
 *
 * @par Common Use Cases
 * - Parsing concatenation indices from edge argument tags (elide_cat.cpp)
 * - Identifying indexed vs non-indexed arguments (execute.cpp)
 * - Ordering iterable function inputs by their index
 *
 * @note Returns -1 for strings without the `[N]` suffix, allowing callers to
 *       distinguish between indexed and non-indexed names.
 * @note The index must be at the end of the string; `name[5]extra` returns -1.
 *
 * @see extract_base_name()
 */
inline int extract_index_if_exists(const std::string& str) {
  static const std::regex pattern(R"(\[(\d+)\]$)");
  std::smatch match;
  if (std::regex_search(str, match, pattern)) {
    return std::stoi(match[1].str());
  }
  return -1;
}

/**
 * @brief Extract the base name by removing the indexed suffix.
 *
 * Removes the `[N]` suffix from indexed name strings, returning just the base name.
 * This is used in conjunction with extract_index_if_exists() to group indexed
 * arguments by their base name, particularly for handling iterable function inputs.
 *
 * The function uses regex pattern `(.*)\[\d+\]$` to capture everything before
 * the bracketed index at the end of the string.
 *
 * @param str The string to parse (e.g., "input[42]", "tensor[0]", "output").
 * @return The base name without the index suffix if pattern matches, otherwise
 *         returns the original string unchanged.
 *
 * @par Usage Examples
 * @code
 * extract_base_name("input[0]")     // Returns "input"
 * extract_base_name("tensor[123]")  // Returns "tensor"
 * extract_base_name("output")       // Returns "output" (no change)
 * extract_base_name("name[5]extra") // Returns "name[5]extra" (no match)
 * @endcode
 *
 * @par Common Use Cases
 * - Grouping indexed arguments by base name in execute.cpp:
 *   ```cpp
 *   std::string base_input_name = extract_base_name(input_name);
 *   unsorted_iterable_generic_kwargs[base_input_name][input_index] = input;
 *   ```
 * - Normalizing argument names for lookup operations
 * - Processing iterable function parameters that are passed as indexed arguments
 *
 * @par Typical Workflow
 * @code
 * std::string arg = "input[2]";
 * int idx = extract_index_if_exists(arg);  // idx = 2
 * if (idx >= 0) {
 *   std::string base = extract_base_name(arg);  // base = "input"
 *   // Group by base name and index
 *   grouped_args[base][idx] = value;
 * }
 * @endcode
 *
 * @note If the string doesn't match the `name[N]` pattern, returns the original
 *       string unchanged, making it safe to use on any string.
 * @note The index pattern must be at the end; `name[5]extra` returns unchanged.
 *
 * @see extract_index_if_exists()
 */
inline std::string extract_base_name(const std::string& str) {
  static const std::regex pattern(R"((.*)\[\d+\]$)");
  std::smatch match;
  if (std::regex_search(str, match, pattern)) {
    return match[1].str();
  }
  return str;
}
#endif