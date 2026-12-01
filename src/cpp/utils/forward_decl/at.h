/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#ifndef FW_DECL_AT_H
#define FW_DECL_AT_H

namespace c10 {
template <typename T>
class ArrayRef;
}  // namespace c10

namespace at {
class Tensor;
using IntArrayRef = c10::ArrayRef<long int>;
}  // namespace at

#endif