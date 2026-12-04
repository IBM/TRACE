/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file cluster_split_l.h
 * @brief Tiling rule algorithm for selecting leaf configuration L and slice
 * counts for wide cluster matrix multiplications.
 *
 * @see split_wide_mm_cluster.cpp
 */

#ifndef CLUSTER_SPLIT_L_H
#define CLUSTER_SPLIT_L_H

class System;

/** @brief Leaf output width (tile size) in elements for the tiling algorithm.
 */
constexpr int kLeafOutputWidth = 512;

/**
 * @brief Selects the leaf configuration L for a cluster_vmm job according to
 * the cluster tiling algorithm.
 *
 * Candidate L options start with {1}.
 * Adds 2 if (num_clusters * 2 >= cluster_n && cluster_m >= 8).
 * Adds 4 if (num_clusters >= cluster_n && cluster_m >= 16).
 * Selects the last option in the list.
 *
 * @param cluster_n Number of output tiles: ceil(out_features / 512).
 * @param cluster_m Number of input tiles: ceil(in_features / 512).
 * @param num_clusters Total number of cluster_vmm resources in the system.
 * @return Selected leaf configuration L in {1, 2, 4}.
 */
int select_tiling_leaf_config(int cluster_n, int cluster_m, int num_clusters);

/**
 * @brief Selects the leaf configuration L for a weight matrix from its
 * dimensions.
 *
 * @param rows Weight rows (out_features).
 * @param columns Weight columns (in_features).
 * @param num_clusters Total number of cluster_vmm resources in the system.
 * @return Selected leaf configuration L in {1, 2, 4}, see
 * select_tiling_leaf_config().
 */
int compute_tiling_leaf_config(int rows, int columns, int num_clusters);

/**
 * @brief Computes the number of slices for a wide matrix multiplication under
 * the tiling algorithm.
 *
 * Number of slices = ceil(cluster_n * L / 4).
 *
 * @param rows Weight rows (out_features).
 * @param columns Weight columns (in_features).
 * @param num_clusters Total number of cluster_vmm resources in the system.
 * @return Number of slices.
 */
int compute_tiling_slices(int rows, int columns, int num_clusters);

/**
 * @brief Counts the number of resources in the system graph that provide the
 * "cluster_vmm" operation.
 *
 * @param system System hardware definition.
 * @return Number of cluster_vmm resources.
 */
int count_cluster_vmm_resources(const System &system);

#endif
