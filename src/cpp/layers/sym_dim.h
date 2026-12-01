/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file sym_dim.h
 * @brief Symbolic dimension handling for dynamic tensor shapes.
 *
 * This file defines the SymDim class which represents tensor dimensions that can be
 * either concrete (known at compile time or concretized during transformations) or
 * symbolic (resolved from hints, cached symbol values, or evaluable expressions).
 * This enables support for dynamic shapes in PyTorch models while maintaining
 * static analysis capabilities during compilation.
 *
 * SymDim uses Python expression evaluation to resolve symbolic dimensions and
 * SymPy canonicalization caching to compare equivalent symbolic expressions.
 *
 * @see TensorSizes
 */

#ifndef SYM_INT_H
#define SYM_INT_H

#include <ghl/cereal/forward_decl.h>
#include <map>
#include <string>
#include "../utils/forward_decl/pybind11.h"

/**
 * @class SymDim
 * @brief Represents a tensor dimension that can be concrete or symbolic.
 *
 * SymDim encapsulates dimensions that may be known statically (concrete) or
 * determined dynamically (symbolic). Symbolic dimensions are represented as string
 * expressions that can be resolved using hints, previously cached symbol values,
 * or Python evaluation of expressions that reference cached symbols.
 *
 * The class maintains a global resolution map for symbolic expressions, uses Python
 * evaluation during resolution, and uses SymPy canonicalization for efficient
 * comparison of equivalent symbolic expressions.
 *
 * @par Concrete vs Symbolic
 * - Concrete: Dimension value is known (e.g., 128, 256)
 * - Symbolic: Dimension is an expression (e.g., "batch_size", "seq_len * 2")
 *
 * @par Resolution
 * Symbolic dimensions can be resolved in three ways:
 * 1. Returning an already concrete value
 * 2. Using a hint provided at construction when resolve(true) is used
 * 3. Looking up a cached symbol value or evaluating the symbolic expression using
 *    cached symbol values
 *
 *
 * @par Example Usage
 * @code
 * // Concrete dimension
 * SymDim batch_size(32);
 *
 * // Symbolic dimension with hint
 * SymDim seq_len("seq_len", 128);
 *
 * // Arithmetic operations
 * SymDim total = batch_size * seq_len;
 *
 * // Resolution
 * int concrete_value = total.resolve(true);  // Use hint
 * @endcode
 */
class SymDim {
  int concrete_int_ = -1;
  std::string sym_int_;
  int hint_ = -1;
  bool concrete_ = true;
  bool resolved_with_hint_ = false;

  static std::map<std::string, int> resolved_syms_;

  // ---- SymPy canonicalization cache ----
  mutable bool canon_valid_ = false;
  mutable std::string canon_key_;  // e.g. sympy.srepr(simplify(expr))

  void invalidate_cache_() const { canon_valid_ = false; }

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);

  static std::string paren_(const std::string& s);

  // Returns stable canonical key for comparison (cached)
  std::string canonicalKey_() const;

 public:
  /**
   * @brief Default constructor creates an uninitialized dimension.
   */
  SymDim() = default;

  /**
   * @brief Constructs a concrete dimension with a known value.
   * @param concrete_int The concrete dimension value
   */
  SymDim(int concrete_int) : concrete_int_(concrete_int), concrete_(true) {}

  /**
   * @brief Constructs a symbolic dimension with an optional hint.
   * @param sym_int Symbolic expression string (e.g., "batch_size", "N*2")
   * @param hint Optional hint value for resolution (default: -1 for no hint)
   */
  explicit SymDim(const std::string& sym_int, int hint = -1) : sym_int_(sym_int), hint_(hint), concrete_(false) {}

  /**
   * @brief Resolves this dimension to a concrete integer value.
   * @param use_hint If true, resolve a symbolic dimension by using its stored hint
   * @return The resolved concrete integer value
   * @throws errors::Runtime If the stored hint conflicts with a cached value
   * @throws pybind11::error_already_set If Python evaluation of a symbolic expression fails
   */
  int resolve(bool use_hint = false);

  /**
   * @brief Sets this dimension to a concrete value.
   * @param concrete_int The concrete value to set
   */
  void set(int concrete_int);

  /**
   * @brief Clears the current concrete value and returns this instance to symbolic state when possible.
   * @param ignore_hint If true, clear even if this instance was resolved with its hint (default: true)
   *
   * If this instance has an empty symbolic expression, or if it was resolved with a
   * hint and @p ignore_hint is false, this function does nothing. Otherwise it resets
   * the concrete value and removes this instance's symbolic expression from the global
   * resolution cache.
   */
  void clear(bool ignore_hint = true) {
    if (sym_int_.empty() || (resolved_with_hint_ && !ignore_hint))
      return;
    concrete_int_ = -1;
    concrete_ = false;
    resolved_syms_.erase(sym_int_);
  }

  /**
   * @brief Checks if this dimension has a concrete value.
   * @return True if concrete, false if symbolic
   */
  bool isConcrete() const { return concrete_; }

  /**
   * @brief Gets the concrete integer value.
   * @return The concrete value
   * @throws errors::BadCast If dimension is not concrete
   */
  int concreteInt() const;

  /**
   * @brief Gets the stored symbolic expression string.
   * @return The symbolic expression string, or an empty string for instances constructed without one
   */
  std::string symInt() const { return sym_int_; }

  /**
   * @brief Explicit conversion to int (calls concreteInt()).
   * @return The concrete integer value
   */
  explicit operator int() const { return concreteInt(); }

  /**
   * @brief Multiply-assign by integer.
   * @param rhs Integer multiplier
   * @return Reference to this SymDim
   */
  SymDim& operator*=(int rhs);

  /**
   * @brief Divide-assign by integer using integer division semantics.
   * @param rhs Integer divisor
   * @return Reference to this SymDim
   * @throws std::invalid_argument If @p rhs is zero
   */
  SymDim& operator/=(int rhs);

  /**
   * @brief Multiply-assign by another SymDim.
   * @param rhs SymDim multiplier
   * @return Reference to this SymDim
   */
  SymDim& operator*=(const SymDim& rhs);

  /**
   * @brief Divide-assign by another SymDim using integer division semantics.
   * @param rhs SymDim divisor
   * @return Reference to this SymDim
   * @throws std::invalid_argument If @p rhs is concrete and equal to zero
   */
  SymDim& operator/=(const SymDim& rhs);

  /**
   * @brief Multiply SymDim by integer.
   * @param lhs SymDim operand
   * @param rhs Integer multiplier
   * @return New SymDim with result
   */
  friend SymDim operator*(SymDim lhs, int rhs) {
    lhs *= rhs;
    return lhs;
  }

  /**
   * @brief Divide SymDim by integer using integer division semantics.
   * @param lhs SymDim operand
   * @param rhs Integer divisor
   * @return New SymDim with result
   * @throws std::invalid_argument If @p rhs is zero
   */
  friend SymDim operator/(SymDim lhs, int rhs) {
    lhs /= rhs;
    return lhs;
  }

  /**
   * @brief Multiply integer by SymDim.
   * @param lhs Integer multiplier
   * @param rhs SymDim operand
   * @return New SymDim with result
   */
  friend SymDim operator*(int lhs, SymDim rhs) {
    rhs *= lhs;
    return rhs;
  }

  /**
   * @brief Divide integer by SymDim using integer division semantics.
   * @param lhs Integer dividend
   * @param rhs SymDim divisor
   * @return New SymDim with result
   * @throws std::invalid_argument If @p rhs is concrete and equal to zero
   */
  friend SymDim operator/(int lhs, const SymDim& rhs);

  /**
   * @brief Multiply two SymDims.
   * @param lhs First SymDim
   * @param rhs Second SymDim
   * @return New SymDim with result
   */
  friend SymDim operator*(SymDim lhs, const SymDim& rhs) {
    lhs *= rhs;
    return lhs;
  }

  /**
   * @brief Divide two SymDims using integer division semantics.
   * @param lhs Dividend SymDim
   * @param rhs Divisor SymDim
   * @return New SymDim with result
   * @throws std::invalid_argument If @p rhs is concrete and equal to zero
   */
  friend SymDim operator/(SymDim lhs, const SymDim& rhs) {
    lhs /= rhs;
    return lhs;
  }

  /**
   * @brief Equality comparison using direct integer comparison for concrete values and canonical form otherwise.
   * @param rhs SymDim to compare with
   * @return True if dimensions are equivalent
   */
  bool operator==(const SymDim& rhs) const;

  /**
   * @brief Inequality comparison.
   * @param rhs SymDim to compare with
   * @return True if dimensions are not equivalent
   */
  bool operator!=(const SymDim& rhs) const { return !(*this == rhs); }

  /**
   * @brief Compare SymDim with integer.
   * @param lhs SymDim operand
   * @param rhs Integer to compare
   * @return True if equal
   */
  friend bool operator==(const SymDim& lhs, int rhs) { return lhs == SymDim(rhs); }

  /**
   * @brief Compare integer with SymDim.
   * @param lhs Integer to compare
   * @param rhs SymDim operand
   * @return True if equal
   */
  friend bool operator==(int lhs, const SymDim& rhs) { return SymDim(lhs) == rhs; }

  /**
   * @brief Stream output operator.
   * @param os Output stream
   * @param v SymDim to output
   * @return Reference to output stream
   */
  friend std::ostream& operator<<(std::ostream& os, const SymDim& v);
};

#endif