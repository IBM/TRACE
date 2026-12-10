/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "edge.h"
#include "implementor.h"
#include "op.h"
#include "resource_node.h"
#include "system.h"

void StatefulResourceNode::verify() const {
  if (base_latency_ < 0)
    throw errors::Runtime("latency must be >= 0");
}

void Op::verify() const {
  StatefulResourceNode::verify();
  try {
    if (width_ <= 0)
      throw errors::Runtime("width must be > 0");
    if (pipeline_stages_ <= 0)
      throw errors::Runtime("pipeline stages must be > 0");
    if (static_energy_ < 0.0 || dynamic_energy_ < 0.0)
      throw errors::Runtime("static and dynamic energy must be >= 0");
  } catch (const std::exception& e) {
    spdlog::error("Error in Op {}: {}", name(), e.what());
    throw;
  }
}

void ResourceNode::verify() const {
  for (const auto& [coordinate, node] : vertices_) {
    node->verify();
  }
}

void System::verify() const {
  try {
    if (node_) {
      node_->verify();
    }
  } catch (const std::exception& e) {
    spdlog::error("Error in system: {}", e.what());
    throw;
  }
}
