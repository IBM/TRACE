/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "register_isomorphism.h"

IsomorphismMap& get_isomorphism_map() {
  static IsomorphismMap iso_map;
  return iso_map;
}