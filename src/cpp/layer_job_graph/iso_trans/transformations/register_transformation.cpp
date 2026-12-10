/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "register_transformation.h"

TransformationMap& get_transformation_map() {
  static TransformationMap transformation_map;
  return transformation_map;
}