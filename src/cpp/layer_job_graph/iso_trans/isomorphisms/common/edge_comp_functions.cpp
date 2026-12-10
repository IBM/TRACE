/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file edge_comp_functions.cpp
 * @brief Implementation of common edge comparison functions for isomorphisms.
 *
 * @see edge_comp_functions.h
 */

#include "edge_comp_functions.h"

IsomorphismType::EdgeCompFunction return_true() {
  return [](const BaseLayerJobGraphType&, const BaseLayerJobGraphType&, const IsomorphismType::EdgeDescriptor,
            const IsomorphismType::EdgeDescriptor) {
    return true;
  };
}