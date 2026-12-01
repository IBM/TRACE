/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "edge.h"
#include <ghl/cereal/cereal.h>

SERIALIZE_CHILD(Dependency, ghl::PrimitiveEdge, argument_tag_)
SERIALIZE_CHILD_NO_ARGS(AntiDependency, ghl::PrimitiveEdge)
CEREAL_REGISTER_DYNAMIC_INIT(edge)