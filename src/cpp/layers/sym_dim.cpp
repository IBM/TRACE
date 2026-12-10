/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "sym_dim.h"
#include <ghl/cereal/cereal.h>
#include <pybind11/eval.h>
#include <pybind11/gil.h>
#include <pybind11/pytypes.h>
#include <ostream>
#include <stdexcept>
#include "../utils/errors.h"

std::map<std::string, int> SymDim::resolved_syms_;

std::string SymDim::paren_(const std::string& s) {
  return "(" + s + ")";
}

int SymDim::resolve(bool use_hint) {
  if (concrete_)
    return concrete_int_;
  else if (use_hint) {
    concrete_int_ = hint_;
    concrete_ = true;
    resolved_with_hint_ = true;
    if (auto it = resolved_syms_.find(sym_int_); it != resolved_syms_.end() && it->second != hint_)
      throw errors::Runtime(std::format("hint {} does not match stored value {} for sym_int {}", hint_, it->second, sym_int_));
    resolved_syms_[sym_int_] = concrete_int_;
    return concrete_int_;
  }
  if (auto it = resolved_syms_.find(sym_int_); it != resolved_syms_.end()) {
    concrete_int_ = it->second;
    concrete_ = true;
    return it->second;
  }
  py::gil_scoped_acquire gil;
  py::dict globals = py::globals();
  for (const auto& [k, v] : resolved_syms_) {
    globals[py::str(k)] = py::int_(v);
  }
  concrete_int_ = py::eval(sym_int_, globals).cast<int>();
  resolved_syms_[sym_int_] = concrete_int_;
  concrete_ = true;
  return concrete_int_;
}

void SymDim::set(int concrete_int) {
  if (concrete_ && concrete_int != concrete_int_)
    throw errors::Runtime(
        std::format("concrete_int {} does not match stored value {} for sym_int {}", concrete_int, concrete_int_, sym_int_));
  concrete_int_ = concrete_int;
  concrete_ = true;
  resolved_syms_[sym_int_] = concrete_int;
}

int SymDim::concreteInt() const {
  if (!concrete_)
    throw errors::BadCast(std::format("SymDim with sym_int_ {} is not concrete. Do you need to call resolve first?", sym_int_));
  else
    return concrete_int_;
}

// ---- SymPy canonicalization (cached) ----
std::string SymDim::canonicalKey_() const {
  if (canon_valid_)
    return canon_key_;

  if (concrete_) {
    canon_key_ = "Int(" + std::to_string(concrete_int_) + ")";
    canon_valid_ = true;
    return canon_key_;
  }

  py::gil_scoped_acquire gil;

  // Import once per process (cached in function statics)
  static py::object sympy;
  static py::object sympify;
  static py::object simplify;
  static py::object srepr;

  if (!sympy) {
    try {
      sympy = py::module_::import("sympy");
      sympify = sympy.attr("sympify");
      simplify = sympy.attr("simplify");
      srepr = sympy.attr("srepr");
    } catch (const py::error_already_set& e) {
      throw std::runtime_error(
          "SymPy is required for symbolic equality/canonicalization but could not be imported. "
          "Install it with: pip install sympy\n"
          "Original error: " +
          std::string(e.what()));
    }
  }

  // Parse -> simplify -> stable repr
  py::object expr = sympify(sym_int_);
  py::object simp = simplify(expr);

  canon_key_ = py::str(srepr(simp)).cast<std::string>();
  canon_valid_ = true;
  return canon_key_;
}

// ---- Operators that mutate must invalidate cache ----
SymDim& SymDim::operator*=(int rhs) {
  invalidate_cache_();
  if (concrete_) {
    concrete_int_ *= rhs;
  } else {
    sym_int_ = paren_(sym_int_) + " * " + std::to_string(rhs);
  }
  return *this;
}

SymDim& SymDim::operator/=(int rhs) {
  if (rhs == 0)
    throw std::invalid_argument("SymDim division by zero");
  invalidate_cache_();
  if (concrete_) {
    concrete_int_ /= rhs;
  } else {
    sym_int_ = paren_(sym_int_) + " // " + std::to_string(rhs);
  }
  return *this;
}

SymDim& SymDim::operator*=(const SymDim& rhs) {
  invalidate_cache_();
  if (concrete_ && rhs.concrete_) {
    concrete_int_ *= rhs.concrete_int_;
  } else if (concrete_) {
    sym_int_ = std::to_string(concrete_int_) + " * " + paren_(rhs.sym_int_);
    concrete_ = false;
  } else if (rhs.concrete_) {
    sym_int_ = paren_(sym_int_) + " * " + std::to_string(rhs.concrete_int_);
  } else {
    sym_int_ = paren_(sym_int_) + " * " + paren_(rhs.sym_int_);
  }
  return *this;
}

SymDim& SymDim::operator/=(const SymDim& rhs) {
  if (rhs.concrete_ && rhs.concrete_int_ == 0)
    throw std::invalid_argument("SymDim division by zero");

  invalidate_cache_();
  if (concrete_ && rhs.concrete_) {
    concrete_int_ /= rhs.concrete_int_;
  } else if (concrete_) {
    sym_int_ = std::to_string(concrete_int_) + " // " + paren_(rhs.sym_int_);
    concrete_ = false;
  } else if (rhs.concrete_) {
    sym_int_ = paren_(sym_int_) + " // " + std::to_string(rhs.concrete_int_);
  } else {
    sym_int_ = paren_(sym_int_) + " // " + paren_(rhs.sym_int_);
  }
  return *this;
}

SymDim operator/(int lhs, const SymDim& rhs) {
  if (rhs.concrete_) {
    if (rhs.concrete_int_ == 0)
      throw std::invalid_argument("SymDim division by zero");
    return SymDim(lhs / rhs.concrete_int_);
  }
  return SymDim(std::to_string(lhs) + " // " + SymDim::paren_(rhs.sym_int_));
}

// ---- Equality ----
bool SymDim::operator==(const SymDim& rhs) const {
  // Fast path
  if (concrete_ && rhs.concrete_)
    return concrete_int_ == rhs.concrete_int_;

  // Compare canonical SymPy keys (cached)
  // This will canonicalize algebraic forms like x+y == y+x and fold constants like 10//2.
  return canonicalKey_() == rhs.canonicalKey_();
}

std::ostream& operator<<(std::ostream& os, const SymDim& v) {
  if (v.concrete_) {
    os << v.concrete_int_;
  } else {
    os << v.sym_int_;
  }
  return os;
}

SERIALIZE_BASE(SymDim, CEREAL_NVP(concrete_int_), CEREAL_NVP(sym_int_), CEREAL_NVP(concrete_))
CEREAL_REGISTER_DYNAMIC_INIT(SymDim)