#ifndef FW_DECL_CEREAL_H
#define FW_DECL_CEREAL_H

namespace cereal {
class access;
template <class T>
class construct;
}  // namespace cereal

//! Prevent link optimization from removing non-referenced static objects
/*! Especially for polymorphic support, we create static objects which
    may not ever be explicitly referenced.  Most linkers will detect this
    and remove the code causing various unpleasant runtime errors.  These
    macros, adopted from Boost (see force_include.hpp) prevent this
    (C) Copyright 2002 Robert Ramey - http://www.rrsd.com .
    Use, modification and distribution is subject to the Boost Software
    License, Version 1.0. (See accompanying file LICENSE_1_0.txt or copy at
    http://www.boost.org/LICENSE_1_0.txt) */

#if defined(_MSC_VER) && !defined(__clang__)
#define CEREAL_FWD_DLL_EXPORT __declspec(dllexport)
#define CEREAL_FWD_USED
#else  // clang or gcc
#define CEREAL_FWD_DLL_EXPORT __attribute__((visibility("default")))
#define CEREAL_FWD_USED __attribute__((__used__))
#endif

//! Forces dynamic initialization of polymorphic support in a
//! previously registered source file
/*! @sa CEREAL_REGISTER_DYNAMIC_INIT

    See CEREAL_REGISTER_DYNAMIC_INIT for detailed explanation
    of how this macro should be used.  The name used should
    match that for CEREAL_REGISTER_DYNAMIC_INIT. */
#define CEREAL_FWD_FORCE_DYNAMIC_INIT(LibName)                                     \
  namespace cereal {                                                               \
  namespace detail {                                                               \
  void CEREAL_FWD_DLL_EXPORT dynamic_init_dummy_##LibName();                       \
  } /* end detail */                                                               \
  } /* end cereal */                                                               \
  namespace {                                                                      \
  struct dynamic_init_##LibName {                                                  \
    dynamic_init_##LibName() { ::cereal::detail::dynamic_init_dummy_##LibName(); } \
  } dynamic_init_instance_##LibName;                                               \
  } /* end anonymous namespace */

#endif