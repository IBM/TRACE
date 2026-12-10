/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file register_isomorphism.h
 * @brief Isomorphism registration system for TRACE graph transformations.
 *
 * This file provides the infrastructure for registering graph isomorphisms
 * in a global registry, enabling dynamic lookup and instantiation of
 * isomorphism transformations by name. The registration system uses a
 * macro-based approach to automatically register isomorphisms at static
 * initialization time.
 *
 * @see apply_isomorphism.h
 */

#ifndef TRANSFORMATIONS_REGISTER_ISOMORPHISM_H
#define TRANSFORMATIONS_REGISTER_ISOMORPHISM_H

#include "../../layer_job_graph_types.h"

/**
 * @brief Macro to register an isomorphism in the global isomorphism map.
 *
 * This macro creates a static registration object that automatically registers
 * an isomorphism factory function in the global isomorphism map during static
 * initialization. The isomorphism can then be retrieved by name using
 * get_isomorphism().
 *
 * The macro expects a `ret_isomorphism` function to be defined in the same
 * scope, which should have the signature:
 * `std::shared_ptr<IsomorphismType> ret_isomorphism(const py::kwargs& kwargs)`
 *
 * @param NAME String literal name for the isomorphism (e.g., "expand_sum").
 *
 * @throws errors::Key If an isomorphism with the same name is already registered.
 *
 * @par Example Usage
 * @code
 * std::shared_ptr<IsomorphismType> ret_isomorphism(const py::kwargs& kwargs) {
 *   return std::make_shared<MyIsomorphism>(kwargs);
 * }
 * REGISTER_ISOMORPHISM("my_isomorphism")
 * @endcode
 *
 * @note This macro must be used at file scope, not within a function or class.
 * @see get_isomorphism_map()
 * @see get_isomorphism()
 */
#define REGISTER_ISOMORPHISM(NAME)                                                                              \
  struct RegisterIsomorphism {                                                                                  \
    RegisterIsomorphism() {                                                                                     \
      if (get_isomorphism_map().contains(NAME))                                                                 \
        throw errors::Key(std::format("Isomorphism with name {} already registered in isomorphism map", NAME)); \
      get_isomorphism_map()[NAME] = ret_isomorphism;                                                            \
    }                                                                                                           \
  };                                                                                                            \
  static RegisterIsomorphism register_isomorphism_instance;

/**
 * @brief Map type for storing registered isomorphism factory functions.
 *
 * Maps isomorphism names (strings) to factory functions that create
 * isomorphism instances. The factory functions accept Python keyword
 * arguments and return shared pointers to IsomorphismType objects.
 */
using IsomorphismMap = std::map<std::string, isoFunctionSignature, std::less<>>;

/**
 * @brief Retrieves the global isomorphism registry.
 *
 * Returns a reference to the singleton map containing all registered
 * isomorphism factory functions. This map is populated at static
 * initialization time by the REGISTER_ISOMORPHISM macro.
 *
 * @return Reference to the global IsomorphismMap singleton.
 *
 * @note The map is implemented as a function-local static to ensure
 *       proper initialization order across translation units.
 *
 * @see REGISTER_ISOMORPHISM
 * @see get_isomorphism()
 */
IsomorphismMap& get_isomorphism_map();

#endif