/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file layer_job_graph_types.h
 * @brief Type definitions and aliases for the layer job graph infrastructure.
 *
 * This header defines the core type aliases used throughout the TRACE layer job graph
 * system. It establishes the concrete types for graph vertices, edges, and related
 * structures by instantiating templates from the graph-hook-library (ghl).
 *
 * Key type definitions:
 * - **VertexType**: Shared pointer to BaseNode (VirtualNode, Job, GlobalIOLayer)
 * - **EdgeType**: Shared pointer to PrimitiveEdge (Dependency, AntiDependency)
 * - **BaseLayerJobGraphType**: Boost bidirectional graph with vertex and edge properties
 * - **LayerJobGraphType**: Extended graph with additional TRACE-specific functionality
 * - **IsomorphismType**: Graph transformation/pattern matching type
 * - **isoFunctionSignature**: Function signature for isomorphism factories
 *
 * These types form the foundation of the graph data structure used to represent
 * neural network computations, enabling graph transformations, hardware mapping,
 * and execution scheduling.
 *
 * @par Design Rationale
 * Using type aliases provides:
 * - Consistent types across the codebase
 * - Flexibility to change underlying implementations
 * - Simplified template instantiations
 * - Clear separation between graph library and domain logic
 *
 * @see LayerJobGraph
 * @see VirtualNode
 * @see Job
 * @see Dependency
 */

#ifndef LAYER_JOB_GRAPH_TYPES
#define LAYER_JOB_GRAPH_TYPES
#include <map>
#include <memory>
#include <string>
#include "../utils/forward_decl/boost.h"
namespace ghl {
template <typename VertexProperties, typename DirectionProperty, typename EdgeProperties>
struct EdgeReplacementStruct;

class BaseNode;
class PrimitiveEdge;
template <typename VertexProperties_, typename DirectionProperty_, typename EdgeProperties_>
class ExtendedGraph;

template <typename T, typename U>
struct generic_vertex_pair;
template <typename VertexProperties_, typename DirectionProperty_, typename EdgeProperties_>
class Isomorphism;

template <typename VertexProperties, typename EdgeProperties = b::no_property, typename GraphProperties = b::no_property>
using DirectedGraph = b::adjacency_list<b::vecS, b::vecS, b::bidirectionalS, VertexProperties, EdgeProperties, GraphProperties, b::listS>;
}  // namespace ghl

namespace pybind11 {
class kwargs;
}
namespace py = pybind11;

using VertexType = std::shared_ptr<ghl::BaseNode>;
using EdgeType = std::shared_ptr<ghl::PrimitiveEdge>;
using BaseLayerJobGraphType = ghl::DirectedGraph<VertexType, EdgeType>;
using LayerJobGraphType = ghl::ExtendedGraph<VertexType, b::bidirectionalS, EdgeType>;
using VertexPairType = ghl::generic_vertex_pair<int, EdgeType>;
using EdgeReplacementStruct = ghl::EdgeReplacementStruct<VertexType, b::bidirectionalS, EdgeType>;
using IsomorphismType = ghl::Isomorphism<VertexType, b::bidirectionalS, EdgeType>;

class System;
using isoFunctionSignature = std::function<std::shared_ptr<IsomorphismType>(const py::kwargs& kwargs)>;

class LayerJobGraph;
#endif