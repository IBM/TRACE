/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include <ghl/cereal/cereal.h>
#include <ghl/cereal/pybind11.h>
#include "implementor.h"
#include "op.h"
#include "resource_node.h"

// resource
// SERIALIZE_CHILD(BaseResource, ghl::BaseNode, CEREAL_NVP(name_), CEREAL_NVP(type_), CEREAL_NVP(parent_))
// SERIALIZE_CHILD(StatefulResource, BaseResource, CEREAL_NVP(base_latency_))
// SERIALIZE_CHILD(ConnectableResource, BaseResource, CEREAL_NVP(connectedTo_), CEREAL_NVP(i_port_), CEREAL_NVP(o_port_))
SERIALIZE_CHILD(ResourceNode, ghl::BaseNode, CEREAL_NVP(name_), CEREAL_NVP(parent_))
// SERIALIZE_CHILD(StatefulResourceNode, ResourceNode, CEREAL_NVP(base_latency_))
CEREAL_REGISTER_DYNAMIC_INIT(resource)

SERIALIZE_CHILD(Op, StatefulResourceNode, CEREAL_NVP(width_), CEREAL_NVP(pipeline_stages_), CEREAL_NVP(pipeline_latency_),
                CEREAL_NVP(static_energy_), CEREAL_NVP(dynamic_energy_), CEREAL_NVP(stationary_), CEREAL_NVP(gatable_))
CEREAL_REGISTER_DYNAMIC_INIT(op)

// interconnect
SERIALIZE_BASE(Coordinate2D, CEREAL_NVP(x_), CEREAL_NVP(y_))

// Implementors
SERIALIZE_BASE(Implementor, name_, width_, transformations_)

// System
// template <class Archive>
// void System::load_and_construct(Archive& ar, cereal::construct<System>& construct) {
// FabricMap fabrics_;
// OpMap ops_;
// ImplementationMap implementations_;
// ar(fabrics_, ops_, implementations_);
// construct(fabrics_, ops_, implementations_);
//}
// template void System::load_and_construct<cereal::JSONInputArchive>(cereal::JSONInputArchive&, cereal::construct<System>&);
// template void System::load_and_construct<cereal::BinaryInputArchive>(cereal::BinaryInputArchive&, cereal::construct<System>&);
// template void System::load_and_construct<cereal::PortableBinaryInputArchive>(cereal::PortableBinaryInputArchive&,
//                                                                             cereal::construct<System>&);
// SERIALIZE_BASE(System, fabrics_, implementations_)
