/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

/**
 * @file vertex_comp_functions.cpp
 * @brief Implementation of common vertex comparison functions for isomorphisms.
 *
 * @see vertex_comp_functions.h
 */

#include "vertex_comp_functions.h"
#include "../../../../jobs/job.h"
#include "../../../../layers/layer.h"

using Vertex = IsomorphismType::VertexDescriptor;

IsomorphismType::VertexCompFunction is_base_layer() {
  return [](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const Vertex, const Vertex v2) {
    auto v = std::dynamic_pointer_cast<VirtualNode>(G2[v2]);
    return v != nullptr && v->unlocked();
  };
}

template <typename T>
IsomorphismType::VertexCompFunction is_vertex_type() {
  return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const Vertex v1, const Vertex v2) {
    auto job2 = std::dynamic_pointer_cast<T>(G2[v2]);
    return job2 != nullptr;
  };
}

template IsomorphismType::VertexCompFunction is_vertex_type<ghl::BaseNode>();
template IsomorphismType::VertexCompFunction is_vertex_type<VirtualNode>();
template IsomorphismType::VertexCompFunction is_vertex_type<GlobalIOLayer>();
template IsomorphismType::VertexCompFunction is_vertex_type<Job>();
template IsomorphismType::VertexCompFunction is_vertex_type<TransferJob>();

IsomorphismType::VertexCompFunction matched_op_name() {
  return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const Vertex v1, const Vertex v2) {
    auto job1 = std::dynamic_pointer_cast<VirtualNode>(G1[v1]);
    auto job2 = std::dynamic_pointer_cast<VirtualNode>(G2[v2]);
    if (job1 == nullptr || job2 == nullptr)
      return false;
    if (job1->opName() == "*")
      return true;
    return job1->opName() == job2->opName() && job2->unlocked();
  };
}

IsomorphismType::VertexCompFunction matched_job_mapping() {
  return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const Vertex v1, const Vertex v2) {
    auto job1 = std::dynamic_pointer_cast<VirtualNode>(G1[v1]);
    auto job2 = std::dynamic_pointer_cast<VirtualNode>(G2[v2]);
    if (job1 == nullptr || job2 == nullptr)
      return false;
    if (job1->mapping() == "*")
      return true;
    return job1->mapping() == job2->mapping() && job2->unlocked();
  };
}

IsomorphismType::VertexCompFunction single_input_edge() {
  return [](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const Vertex, const Vertex v2) {
    return b::in_degree(v2, G2) == 1;
  };
}

IsomorphismType::VertexCompFunction single_output_edge() {
  return [](const BaseLayerJobGraphType&, const BaseLayerJobGraphType& G2, const Vertex, const Vertex v2) {
    return b::out_degree(v2, G2) == 1;
  };
}

IsomorphismType::VertexCompFunction matched_tensor_size() {
  return [](const BaseLayerJobGraphType& G1, const BaseLayerJobGraphType& G2, const Vertex v1, const Vertex v2) {
    auto job1 = std::dynamic_pointer_cast<Job>(G1[v1]);
    auto job2 = std::dynamic_pointer_cast<Job>(G2[v2]);
    return job1 != nullptr && job2 != nullptr && job1->tensorSizes() == job2->tensorSizes() && job2->unlocked();
  };
}