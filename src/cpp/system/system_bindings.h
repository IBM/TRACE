/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file system_bindings.h
 * @brief Python bindings for the hardware system module.
 *
 * This file declares the pybind11 binding functions for the complete hardware
 * system representation, including:
 * - **System**: Top-level hardware architecture container
 * - **ResourceNode hierarchy**: Hierarchical hardware resources (ResourceNode, StatefulResourceNode)
 * - **Op**: Hardware operation units with performance characteristics
 * - **Implementor**: Hardware units implementing specific operations
 * - **InterconnectEdge**: Physical connections between resources
 * - **Coordinate2D**: 2D positioning in the resource graph
 *
 * These bindings expose the C++ hardware model to Python, enabling:
 * - System construction from YAML configuration
 * - Resource hierarchy traversal and lookup
 * - Operation mapping and implementation selection
 * - Graph-based analysis and visualization
 * - System verification and validation
 *
 * The bindings are implemented in system_bindings.cpp and registered with the
 * main Python module during initialization.
 *
 * @see system_bindings.cpp
 * @see System
 * @see ResourceNode
 * @see Op
 * @see Implementor
 * @see InterconnectEdge
 */

#ifndef SYSTEM_BASE_RESOURCE_BINDINGS_H
#define SYSTEM_BASE_RESOURCE_BINDINGS_H

#include "../utils/forward_decl/pybind11.h"
#include "../utils/latency_bindings.h"

/**
 * @brief Binds the Op class to the Python interface.
 *
 * Creates Python bindings for the Op class, which represents hardware operation
 * units with performance characteristics. Exposes:
 * - Constructor with full specification (id, name, type, width, pipeline, latency, energy, area, flags)
 * - cloneResource() method for creating Op copies
 * - Property accessors: width(), pipelineStages() (getter/setter), area(), stationary()
 *
 * The Op class inherits from StatefulResourceNode, so base class methods are also available.
 *
 * @param m Python module where the bindings will be registered.
 *
 * @see Op
 * @see StatefulResourceNode
 */
void op_bindings(const py::module_& m);

/**
 * @brief Binds the Implementor class to the Python interface.
 *
 * Creates Python bindings for the Implementor class, which represents hardware
 * units that implement specific operations. Exposes:
 * - Constructor taking name, type, tags, width, and transformations
 *
 * Implementors are defined in the system YAML under "ops:" and map high-level
 * operations to hardware implementations with associated transformations.
 *
 * @param m Python module where the bindings will be registered.
 *
 * @see Implementor
 * @see System
 */
void implementor_bindings(const py::module_& m);

/**
 * @brief Binds the InterconnectEdge class and enum to the Python interface.
 *
 * Creates Python bindings for interconnect-related types:
 * - InterconnectEdgeType enum with values: UNI, BI, DUAL
 * - InterconnectEdge class representing physical connections between resources
 *
 * Exposes InterconnectEdge:
 * - Constructor with full specification (src, trg, name, type, edge_type, width,
 *   latency, pipeline, staging, energy, gatable, following_edge_type, report_category, channels)
 * - Property accessors: width(), base_latency(), pipelineStages() (getter/setter),
 *   channels() (getter/setter)
 *
 * @param m Python module where the bindings will be registered.
 *
 * @see InterconnectEdge
 * @see InterconnectEdgeType
 */
void interconnect_edge_bindings(const py::module_& m);

/**
 * @brief Binds the ResourceNode hierarchy to the Python interface.
 *
 * Creates Python bindings for the resource node class hierarchy:
 * - Coordinate2D: 2D coordinate class with x(), y() accessors and comparison operators
 * - ResourceNode: Base class for hierarchical hardware resources with constructor,
 *   cloneResource(), verify(), and parent() methods
 * - StatefulResourceNode: Extension with execution state, exposing constructor with
 *   name, type, base_latency, and latency_lambda parameters
 *
 * ResourceNode represents the hierarchical structure of hardware resources, supporting
 * arbitrary nesting depth with 2D spatial layout.
 *
 * @param m Python module where the bindings will be registered.
 *
 * @see ResourceNode
 * @see StatefulResourceNode
 * @see Coordinate2D
 */
void resource_node_bindings(const py::module_& m);

/**
 * @brief Binds the System class to the Python interface.
 *
 * Creates Python bindings for the System class, which is the top-level container
 * for the complete hardware architecture. Exposes:
 * - Constructor taking root ResourceNode, OpMap, and ImplementationMap
 * - resource_node(): Get the root of the resource hierarchy
 * - ops(): Get the operation implementors map
 * - implementations(): Get the high-level to hardware operation mappings
 * - graph(): Get the Boost graph representation
 * - getResource(): Find a resource by hierarchical ID path
 * - verify(): Validate the entire system configuration
 *
 * The System manages the hardware hierarchy, operation mappings, and graph
 * representation used throughout compilation for mapping, placement, routing,
 * and scheduling.
 *
 * @param m Python module where the bindings will be registered.
 *
 * @see System
 * @see ResourceNode
 * @see Implementor
 */
void system_bindings(const py::module_& m);

#endif