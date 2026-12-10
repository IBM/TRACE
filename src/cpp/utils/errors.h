/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file errors.h
 * @brief Custom exception classes with integrated logging.
 *
 * This file defines a hierarchy of exception classes that automatically log
 * error messages using spdlog when thrown. All exceptions derive from SPDLogError
 * which integrates with the logging system to ensure errors are captured in logs.
 *
 * The exception hierarchy provides semantic error types for different failure
 * scenarios throughout the TRACE codebase.
 *
 * @see spdlog
 */

#ifndef UTILS_ERRORS_H
#define UTILS_ERRORS_H

#include <spdlog/spdlog.h>
#include <sstream>

using spdlevel = spdlog::level::level_enum;

namespace errors {

/**
 * @class SPDLogError
 * @brief Base exception class with automatic logging via spdlog.
 *
 * SPDLogError extends std::logic_error to provide automatic error logging
 * when exceptions are thrown. The what() method is overridden to log the
 * error message using spdlog::error() before returning the message.
 *
 * All TRACE-specific exceptions should derive from this class to ensure
 * consistent error logging behavior.
 *
 * @see NotImplemented
 * @see Runtime
 * @see BadCast
 */
class SPDLogError : public std::logic_error {
  using std::logic_error::logic_error;

 public:
  /**
   * @brief Logs the error message and returns it.
   * @return Error message string
   */
  const char* what() const noexcept override {
    const char* msg = std::logic_error::what();
    spdlog::error("{}", msg);
    return msg;
  }
};

/**
 * @class NotImplemented
 * @brief Exception for unimplemented functionality.
 *
 * Thrown when code reaches a function or feature that has not yet been
 * implemented. Useful during development to mark incomplete code paths.
 */
class NotImplemented : public SPDLogError {
 public:
  explicit NotImplemented(const std::string& msg = "Function not yet implemented") : SPDLogError(msg) {};
};

/**
 * @class IO
 * @brief Exception for input/output errors.
 *
 * Thrown when file I/O operations fail, such as reading YAML configurations
 * or writing performance logs.
 */
class IO : public SPDLogError {
 public:
  explicit IO(const std::string& msg = "IO Error") : SPDLogError(msg) {};
};

/**
 * @class BadCast
 * @brief Exception for type casting failures.
 *
 * Thrown when dynamic casts or type conversions fail, typically when
 * converting between Python and C++ types or between node types in the graph.
 */
class BadCast : public SPDLogError {
 public:
  explicit BadCast(const std::string& msg = "bad_cast") : SPDLogError(msg) {};
};

/**
 * @class Runtime
 * @brief Exception for general runtime errors.
 *
 * Thrown for various runtime failures that don't fit other specific
 * exception categories, such as invalid state or unexpected conditions.
 */
class Runtime : public SPDLogError {
 public:
  explicit Runtime(const std::string& msg = "Runtime error") : SPDLogError(msg) {};
};

/**
 * @class Key
 * @brief Exception for key lookup failures.
 *
 * Thrown when accessing maps or dictionaries with invalid keys, such as
 * looking up non-existent resources or arguments.
 */
class Key : public SPDLogError {
 public:
  explicit Key(const std::string& msg = "Key error") : SPDLogError(msg) {};
};

/**
 * @class OutOfRange
 * @brief Exception for out-of-range access.
 *
 * Thrown when accessing arrays, vectors, or other containers with invalid
 * indices or when values exceed valid ranges.
 */
class OutOfRange : public SPDLogError {
 public:
  explicit OutOfRange(const std::string& msg = "Out of range error") : SPDLogError(msg) {};
};

/**
 * @class Verify
 * @brief Exception for verification failures.
 *
 * Thrown when code verification or validation checks fail, indicating
 * potential bugs or incorrect assumptions that need investigation.
 */
class Verify : public SPDLogError {
 public:
  explicit Verify(const std::string& msg = "Verify this code") : SPDLogError(msg) {};
};

/**
 * @class Graph
 * @brief Exception for graph-related errors.
 *
 * Thrown when graph operations fail, such as invalid graph transformations,
 * missing edges, or topological sort failures.
 */
class Graph : public SPDLogError {
 public:
  explicit Graph(const std::string& msg = "Graph error") : SPDLogError(msg) {};
};

/**
 * @class early_exit
 * @brief Exception for early termination of graph traversal.
 *
 * Used internally to exit depth-first search (DFS) or other graph traversal
 * algorithms early when a target condition is met. Not an error condition.
 */
class early_exit : public std::exception {
  const char* what() const noexcept override { return "DFS Early Exit"; }
};
}  // namespace errors

/**
 * @brief Logs a message only once per unique message content.
 *
 * This utility function prevents log spam by tracking previously logged messages
 * and only logging each unique message once. Useful for warnings in loops or
 * frequently called code paths.
 *
 * @tparam Args Variadic template for format arguments
 * @param level Log level (e.g., spdlog::level::warn)
 * @param fmt Format string for the log message
 * @param spdargs Arguments to format into the message
 */
template <typename... Args>
void inform_once(spdlevel level, spdlog::format_string_t<Args...> fmt, Args&&... spdargs) {
  static std::vector<std::string> written_strings;
  std::stringstream ss;
  ((ss << spdargs << " "), ...);
  std::string result = ss.str();
  if (std::ranges::find(written_strings, result) != written_strings.end())
    return;
  written_strings.push_back(result);
  if (level == spdlevel::warn) {
    spdlog::warn(fmt, std::forward<Args>(spdargs)...);
  }
}
#endif