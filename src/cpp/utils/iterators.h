/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file iterators.h
 * @brief Boost Graph Library iterator utilities with automatic shared pointer casting.
 *
 * This file provides convenience functions for iterating over Boost Graph Library (BGL)
 * graphs while automatically casting vertex and edge properties to shared pointers of
 * specific types. These utilities simplify graph traversal code by combining iteration
 * with type casting in a single operation.
 *
 * @warning Only include this file in .cpp files. Including in headers will significantly
 *          increase compilation time due to the Boost range adaptor templates.
 *
 * @note All functions use `std::dynamic_pointer_cast`, so the graph's property types
 *       must be compatible with the requested template parameter types.
 *
 * @see split_sym_dim.cpp for usage examples
 */
#ifndef ITERATORS_H
#define ITERATORS_H

#include <boost/graph/graph_traits.hpp>
#include <boost/range/adaptor/transformed.hpp>
#include <boost/range/iterator_range_core.hpp>

/**
 * @brief Iterate over all vertices in a graph with automatic property casting.
 *
 * Creates an iterator range over all vertices in the graph, automatically casting
 * each vertex's property to a shared pointer of the specified type. This is useful
 * when you need to access typed vertex properties during graph traversal.
 *
 * @tparam VertexProps The target type for vertex property casting (e.g., VirtualNode)
 * @tparam Graph The Boost graph type (typically inferred from parameter)
 * @param g The graph to iterate over
 * @return A Boost range that yields std::pair<vertex_descriptor, std::shared_ptr<VertexProps>>
 *         for each vertex in the graph
 *
 * @note The returned shared pointers may be null if the dynamic cast fails
 *
 * Example usage from split_sym_dim.cpp:
 * @code
 * for (auto [v, node] : vertices_as_shared_ptr<VirtualNode>(base)) {
 *   if (node->opName() == "trace_ops::tag_input") {
 *     // Process tagged input nodes
 *   }
 * }
 * @endcode
 */
template <typename VertexProps, typename Graph>
auto vertices_as_shared_ptr(Graph& g) {
  using V = typename b::graph_traits<Graph>::vertex_descriptor;
  return b::make_iterator_range(b::vertices(g)) |
         b::adaptors::transformed([&](V v) { return std::make_pair(v, std::dynamic_pointer_cast<VertexProps>(g[v])); });
}

/**
 * @brief Iterate over all edges in a graph with automatic property casting.
 *
 * Creates an iterator range over all edges in the graph, automatically casting
 * each edge's property to a shared pointer of the specified type. This is useful
 * when you need to access typed edge properties during graph traversal.
 *
 * @tparam EdgeProps The target type for edge property casting (e.g., Dependency)
 * @tparam Graph The Boost graph type (typically inferred from parameter)
 * @param g The graph to iterate over
 * @return A Boost range that yields std::pair<edge_descriptor, std::shared_ptr<EdgeProps>>
 *         for each edge in the graph
 *
 * @note The returned shared pointers may be null if the dynamic cast fails
 *
 * Example usage from split_sym_dim.cpp:
 * @code
 * std::vector<EdgeInfo> filtered_edges;
 * for (auto [e, edge] : edges_as_shared_ptr<Dependency>(nodes_to_split)) {
 *   Vertex u = b::source(e, nodes_to_split);
 *   Vertex v = b::target(e, nodes_to_split);
 *   filtered_edges.push_back({u, v, edge});
 * }
 * @endcode
 */
template <typename EdgeProps, typename Graph>
auto edges_as_shared_ptr(Graph& g) {
  using E = typename b::graph_traits<Graph>::edge_descriptor;
  return b::make_iterator_range(b::edges(g)) |
         b::adaptors::transformed([&](E e) { return std::make_pair(e, std::dynamic_pointer_cast<EdgeProps>(g[e])); });
}

/**
 * @brief Iterate over incoming edges to a vertex with automatic property casting.
 *
 * Creates an iterator range over all edges incoming to the specified vertex,
 * automatically casting both the source vertex properties and edge properties
 * to shared pointers of the specified types. This provides complete information
 * about each incoming connection in a single iteration.
 *
 * @tparam VertexProps The target type for vertex property casting (e.g., VirtualNode)
 * @tparam EdgeProps The target type for edge property casting (e.g., Dependency)
 * @tparam Vertex The vertex descriptor type (typically inferred from parameter)
 * @tparam Graph The Boost graph type (typically inferred from parameter)
 * @param v The target vertex whose incoming edges to iterate over
 * @param g The graph containing the vertex
 * @return A Boost range that yields std::tuple<source_vertex, std::shared_ptr<VertexProps>,
 *         edge_descriptor, std::shared_ptr<EdgeProps>> for each incoming edge
 *
 * @note The returned shared pointers may be null if the dynamic casts fail
 *
 * Example usage pattern:
 * @code
 * for (auto [src_v, src_node, e, edge] : input_edges_as_shared_ptrs<VirtualNode, Dependency>(v, graph)) {
 *   // Process incoming edge from src_v to v
 *   if (src_node && edge) {
 *     // Both casts succeeded
 *   }
 * }
 * @endcode
 */
template <typename VertexProps, typename EdgeProps, typename Vertex, typename Graph>
auto input_edges_as_shared_ptrs(Vertex v, Graph& g) {
  using E = typename b::graph_traits<Graph>::edge_descriptor;
  return b::make_iterator_range(b::in_edges(v, g)) | b::adaptors::transformed([&](E e) {
           const Vertex src_v = b::source(e, g);
           return std::make_tuple(src_v, std::dynamic_pointer_cast<VertexProps>(g[src_v]), e, std::dynamic_pointer_cast<EdgeProps>(g[e]));
         });
}

/**
 * @brief Iterate over outgoing edges from a vertex with automatic property casting.
 *
 * Creates an iterator range over all edges outgoing from the specified vertex,
 * automatically casting both the target vertex properties and edge properties
 * to shared pointers of the specified types. This provides complete information
 * about each outgoing connection in a single iteration.
 *
 * @tparam VertexProps The target type for vertex property casting (e.g., VirtualNode)
 * @tparam EdgeProps The target type for edge property casting (e.g., Dependency)
 * @tparam Vertex The vertex descriptor type (typically inferred from parameter)
 * @tparam Graph The Boost graph type (typically inferred from parameter)
 * @param v The source vertex whose outgoing edges to iterate over
 * @param g The graph containing the vertex
 * @return A Boost range that yields std::tuple<target_vertex, std::shared_ptr<VertexProps>,
 *         edge_descriptor, std::shared_ptr<EdgeProps>> for each outgoing edge
 *
 * @note The returned shared pointers may be null if the dynamic casts fail
 *
 * Example usage pattern:
 * @code
 * for (auto [trg_v, trg_node, e, edge] : output_edges_as_shared_ptrs<VirtualNode, Dependency>(v, graph)) {
 *   // Process outgoing edge from v to trg_v
 *   if (trg_node && edge) {
 *     // Both casts succeeded
 *   }
 * }
 * @endcode
 */
template <typename VertexProps, typename EdgeProps, typename Vertex, typename Graph>
auto output_edges_as_shared_ptrs(Vertex v, Graph& g) {
  using E = typename b::graph_traits<Graph>::edge_descriptor;
  return b::make_iterator_range(b::out_edges(v, g)) | b::adaptors::transformed([&](E e) {
           const Vertex trg_v = b::target(e, g);
           return std::make_tuple(trg_v, std::dynamic_pointer_cast<VertexProps>(g[trg_v]), e, std::dynamic_pointer_cast<EdgeProps>(g[e]));
         });
}

#endif