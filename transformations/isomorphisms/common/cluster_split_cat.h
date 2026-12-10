/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file cluster_split_cat.h
 * @brief Lookup of the system op that executes the `aten::cat` joining the
 * slice outputs of a split matrix multiplication.
 *
 * @see split_wide_mm_cluster.cpp
 */

#ifndef CLUSTER_SPLIT_CAT_H
#define CLUSTER_SPLIT_CAT_H

#include <string>

class System;

/**
 * @struct ClusterCatOp
 * @brief The system op (implementor) that executes the joining `aten::cat`.
 */
struct ClusterCatOp {
  std::string mapping; ///< Op name used as job mapping (e.g. `staging_cat`).
  int width; ///< Width of the op, used as job width like `lower_layers_to_jobs`
             ///< does.
};

/**
 * @brief Finds the op of type `cat` that is offered by exactly one resource of
 * the system.
 *
 * @param system System hardware definition.
 * @return Name and width of the op.
 * @throws errors::Runtime If no resource offers an op of type `cat`, or if
 * several resources/ops of type `cat` exist.
 * @throws errors::Key If the op is not defined in the system op map.
 */
ClusterCatOp find_cluster_cat_op(const System &system);

#endif
