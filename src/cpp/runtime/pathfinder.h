/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file pathfinder.h
 * @brief Legacy pathfinding helpers for small interconnect-grid topologies.
 *
 * This file provides legacy pathfinding utilities for calculating routes through
 * 2D grid representations of interconnect networks. It includes helpers for
 * node-blocked and interconnect-blocked searches, queue/path storage, and
 * interconnect-ID encoding.
 *
 * Key components:
 * - NodePath: Grid coordinate used by the pathfinding helpers
 * - Queue: Fixed-capacity BFS queue storage
 * - Path: Fixed-capacity sequence of grid nodes
 * - AllPaths: Container for multiple discovered paths
 *
 * Parts of the current implementation assume fixed-size storage and a hardcoded
 * 3x3 interconnect encoding scheme.
 *
 * @par Legacy
 * This code is legacy and is currently unused in the codebase.
 *
 * @see TransferJob
 * @see InterconnectEdge
 */

#ifndef PATHFINDING_H
#define PATHFINDING_H

#include <ghl/cereal/forward_decl.h>
#include <stdbool.h>
#include <array>
#include <vector>

#define MAX_QUEUE_SIZE 9  ///< Fixed storage capacity of the queue backing array
#define MAX_PATH_SIZE 12  ///< Fixed storage capacity of a stored path
#define MAX_PATHS 10      ///< Maximum number of alternative paths stored by store_path()

/**
 * @struct NodePath
 * @brief Represents a 2D coordinate in the legacy interconnect grid.
 *
 * NodePath identifies positions in the grid representation used by the legacy
 * pathfinding helpers. Each node corresponds to a resource or interconnect
 * junction in the modeled topology.
 *
 * @par Usage
 * Used to represent source, destination, and intermediate waypoints in
 * computed routes.
 */
typedef struct {
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);
  int x;  ///< X coordinate in the grid
  int y;  ///< Y coordinate in the grid
} NodePath;

/**
 * @struct Queue
 * @brief Simple queue storage for legacy BFS pathfinding.
 *
 * This is a linear array-backed queue used by breadth-first search algorithms
 * to explore the interconnect grid. The implementation does not wrap indices
 * or enforce bounds.
 */
typedef struct {
  NodePath nodes[MAX_QUEUE_SIZE];  ///< Array of nodes in the queue
  int front;                       ///< Index of front element
  int rear;                        ///< Index of rear element
} Queue;

/**
 * @struct Path
 * @brief Represents a complete route through the legacy interconnect grid.
 *
 * Path stores a sequence of NodePath coordinates representing a route from
 * source to destination. The path is stored in a fixed-size array with a
 * maximum capacity of MAX_PATH_SIZE nodes.
 *
 * @par Storage
 * Uses a fixed-capacity array (MAX_PATH_SIZE = 12) to store the sequence of
 * grid coordinates. The actual number of nodes in the path is tracked by the
 * size member.
 *
 * @see NodePath
 * @see AllPaths
 * @see find_path_nodes_blocked()
 * @see find_path_interconnect_blocked()
 * @see map_path_inteconnect()
 */
typedef struct {
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar);
  std::array<NodePath, MAX_PATH_SIZE> path;  ///< Sequence of nodes forming the route (max 12 nodes)
  int size = 0;                              ///< Number of valid nodes currently stored in the path
} Path;

/**
 * @struct AllPaths
 * @brief Container for multiple alternative paths.
 *
 * Stores multiple discovered paths between a source and destination.
 */
typedef struct {
  Path paths[MAX_PATHS];  ///< Array of alternative paths
  int num_paths;          ///< Number of valid paths stored
} AllPaths;

/**
 * @brief Initializes an empty queue.
 *
 * @param q Pointer to the queue to initialize.
 */
void init_queue(Queue* q);

/**
 * @brief Checks whether the queue is empty.
 *
 * @param q Pointer to the queue to check.
 * @return True if the queue is empty; otherwise false.
 */
bool is_empty(Queue* q);

/**
 * @brief Adds a node to the rear of the queue.
 *
 * @param q Pointer to the queue.
 * @param node Node to enqueue.
 *
 * @note The current implementation does not enforce queue-capacity bounds.
 */
void enqueue(Queue* q, NodePath node);

/**
 * @brief Removes and returns the front node from the queue.
 *
 * @param q Pointer to the queue.
 * @return The dequeued node.
 */
NodePath dequeue(Queue* q);

/**
 * @brief Checks whether coordinates are within grid bounds.
 *
 * @param x X coordinate to check.
 * @param y Y coordinate to check.
 * @param rows Number of rows in the grid.
 * @param cols Number of columns in the grid.
 * @return True if the coordinates are valid; otherwise false.
 */
bool is_valid(int x, int y, int rows, int cols);

/**
 * @brief Checks whether a node appears in the blocked-node list.
 *
 * @param blocked Array of blocked nodes.
 * @param blocked_size Number of blocked nodes.
 * @param x X coordinate to check.
 * @param y Y coordinate to check.
 * @return True if the node is blocked; otherwise false.
 */
bool is_blocked(NodePath blocked[], int blocked_size, int x, int y);

/**
 * @brief Finds a path while avoiding blocked nodes using BFS.
 *
 * @param rows Number of rows in the grid.
 * @param cols Number of columns in the grid.
 * @param start Starting node.
 * @param end Destination node.
 * @param blocked Array of blocked nodes to avoid.
 * @param blocked_size Number of blocked nodes.
 * @return Path from start to end, or an empty path if none exists.
 *
 * @note The current implementation uses stack-allocated rows x cols
 * visited/path state.
 */
Path find_path_nodes_blocked(int rows, int cols, NodePath start, NodePath end, NodePath blocked[], int blocked_size);

/**
 * @brief Stores a path in the AllPaths container.
 *
 * @param all_paths Pointer to the AllPaths container.
 * @param path Array of nodes forming the path.
 * @param path_length Number of nodes in the path.
 *
 * @note Paths beyond MAX_PATHS are discarded by the current implementation.
 */
void store_path(AllPaths* all_paths, NodePath path[], int path_length);

/**
 * @brief Gets the interconnect identifier between two adjacent nodes.
 *
 * @param from Source node.
 * @param to Destination node.
 * @return Interconnect identifier using the implementation's hardcoded 3x3 encoding.
 */
int get_interconnect_value(NodePath from, NodePath to);

/**
 * @brief Maps a path to its sequence of interconnect identifiers.
 *
 * @param path The path to map.
 * @return Vector of interconnect IDs along the path.
 */
std::vector<int> map_path_inteconnect(const Path& path);

/**
 * @brief Recursively finds all paths between nodes using DFS.
 *
 * @param rows Number of rows in the grid.
 * @param cols Number of columns in the grid.
 * @param start Starting node.
 * @param end Destination node.
 * @param visited Fixed 3x3 array tracking visited nodes.
 * @param path Current path being explored.
 * @param path_length Current path length.
 * @param all_paths Pointer to the container for storing found paths.
 */
void find_all_paths(int rows, int cols, NodePath start, NodePath end, bool visited[3][3], NodePath path[], int path_length,
                    AllPaths* all_paths);

/**
 * @brief Checks whether an interconnect between two nodes is blocked.
 *
 * @param blocked_interconnects Vector of blocked interconnect IDs.
 * @param from Source node.
 * @param to Destination node.
 * @return True if the interconnect is blocked; otherwise false.
 */
bool is_interconnect_blocked(std::vector<int>& blocked_interconnects, NodePath from, NodePath to);

/**
 * @brief Finds a path while avoiding blocked interconnects using BFS.
 *
 * @param rows Number of rows in the grid.
 * @param cols Number of columns in the grid.
 * @param start Starting node.
 * @param end Destination node.
 * @param blocked_interconnects Vector of blocked interconnect IDs to avoid.
 * @return Path from start to end, or an empty path if none exists.
 *
 * @note The current implementation uses stack-allocated rows x cols
 * visited/path state.
 */
Path find_path_interconnect_blocked(int rows, int cols, NodePath start, NodePath end, std::vector<int>& blocked_interconnects);

CEREAL_FWD_FORCE_DYNAMIC_INIT(pathfinder)

#endif