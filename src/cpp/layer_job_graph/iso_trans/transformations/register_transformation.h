/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file register_transformation.h
 * @brief Transformation registration system for layer job graph transformations.
 *
 * This file provides the infrastructure for registering and managing transformations
 * that modify layer job graphs. Transformations are registered at static initialization
 * time using the REGISTER_TRANSFORMATION macro and stored in a global registry.
 *
 * The registration system enables a plugin-like architecture where transformations
 * can be added without modifying the core transformation application logic.
 *
 * @see apply_transformation.h
 */

#ifndef TRANSFORMATIONS_REGISTER_TRANSFORMATION_H
#define TRANSFORMATIONS_REGISTER_TRANSFORMATION_H

#include "../../../utils/errors.h"
#include "../../layer_job_graph_types.h"
/**
 * @brief Registers a transformation function in the global transformation map.
 *
 * This macro creates a static registration object that adds the transformation
 * to the global registry during static initialization. Each transformation must
 * have a unique name.
 *
 * @param NAME String literal name for the transformation (must be unique).
 * @param FUNC Lambda or function matching transformationFunctionSignature.
 *
 * @par Usage
 * Place this macro in an anonymous namespace at the end of a transformation
 * implementation file:
 * @code
 * transformationFunctionSignature my_transform = [](const py::kwargs& kwargs) {
 *     // Implementation...
 * };
 *
 * namespace {
 * REGISTER_TRANSFORMATION("my_transform", my_transform)
 * }
 * @endcode
 *
 * @throws errors::Key if transformation_map already contains transformation by same name.
 *
 * @see transformationFunctionSignature
 * @see get_transformation_map()
 */
#define REGISTER_TRANSFORMATION(NAME, FUNC)                                                                           \
  struct RegisterTransformation {                                                                                     \
    RegisterTransformation() {                                                                                        \
      if (get_transformation_map().contains(NAME))                                                                    \
        throw errors::Key(std::format("Transformation with name {} already registered in transformation map", NAME)); \
      get_transformation_map()[NAME] = FUNC;                                                                          \
    }                                                                                                                 \
  };                                                                                                                  \
  static RegisterTransformation register_transformation_instance;

/**
 * @brief Function signature for transformation implementations.
 *
 * All transformations must conform to this signature, accepting Python keyword
 * arguments that provide the graph and transformation-specific parameters.
 *
 * @param kwargs Python keyword arguments
 */
using transformationFunctionSignature = std::function<void(const py::kwargs& kwargs)>;

/**
 * @brief Map type for storing registered transformations.
 *
 * Maps transformation names (strings) to their implementation functions.
 */
using TransformationMap = std::map<std::string, transformationFunctionSignature, std::less<>>;

/**
 * @brief Returns the global transformation registry.
 *
 * This function provides access to the singleton transformation map that stores
 * all registered transformations. The map is populated during static initialization
 * by REGISTER_TRANSFORMATION macro invocations.
 *
 * @return Reference to the global TransformationMap.
 *
 * @par Example
 * @code
 * auto& transformations = get_transformation_map();
 * if (transformations.contains("split_sym_dim")) {
 *     transformations["split_sym_dim"](kwargs);
 * }
 * @endcode
 *
 * @note The map is created on first access and persists for the program lifetime.
 *
 * @see TransformationMap
 * @see REGISTER_TRANSFORMATION
 * @see apply_transformation
 */
TransformationMap& get_transformation_map();

#endif
