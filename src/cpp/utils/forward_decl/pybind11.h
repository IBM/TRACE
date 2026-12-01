/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#ifndef FW_DECL_PYBIND11_H
#define FW_DECL_PYBIND11_H

namespace pybind11 {
class module_;
class args;
class kwargs;
class dict;
class object;
}  // namespace pybind11

namespace py = pybind11;

#if !defined(PYBIND11_EXPORT)
#if defined(WIN32) || defined(_WIN32)
#define PYBIND11_EXPORT __declspec(dllexport)
#else
#define PYBIND11_EXPORT __attribute__((visibility("default")))
#endif
#endif

#endif