# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16.0)
project(trace C CXX)

# Add cmake directory to search for custom cmake functions
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake ${CMAKE_MODULE_PATH})

# CXX options
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_FLAGS_DEBUG "-g -ggdb -O0")

add_compile_options(-Winvalid-pch)

option(DO_DEBUG "Enabling debug mode" ON)
set(PRECOMPILE ON)
set(CHECK_UNWANTED_INCLUDES OFF)

if(DO_DEBUG)
  add_definitions(-DDO_DEBUG)
  set(CMAKE_BUILD_TYPE Debug)
endif()

if(WIN32)
  if(DO_DEBUG)
    set(CMAKE_CXX_FLAGS_DEBUG "/DDEBUG:FULL /Zi /EHsc /std:c++17 /bigobj /O0 /Oy- /D_CRT_SECURE_NO_WARNINGS")
  endif()
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Python
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
include_directories(${Python3_INCLUDE_DIRS}) # order matters (before pybind)

# Boost
include(cmake/CPM.cmake)

set(BOOST_INCLUDE_LIBRARIES "filesystem;headers;format;graph")
CPMAddPackage(
  NAME Boost
  VERSION 1.86.0
  URL https://github.com/boostorg/boost/releases/download/boost-1.86.0/boost-1.86.0-cmake.tar.xz
  OPTIONS "BOOST_ENABLE_CMAKE ON"
)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(TORCH_DIR ${TORCH_CMAKE_PREFIX_PATH}/Torch)

list(PREPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)

include_directories(${TORCH_INCLUDE_DIRS})
link_directories(${TORCH_LIB_DIR})

if(CMAKE_COMPILER_IS_GNUCXX)
  # check for pytorch's ABI
  execute_process(COMMAND ${Python_EXECUTABLE} -c "import torch; print('1' if torch._C._GLIBCXX_USE_CXX11_ABI else '0')"
    OUTPUT_VARIABLE OUTPUT_GNU_ABI
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  add_compile_definitions("_GLIBCXX_USE_CXX11_ABI=${OUTPUT_GNU_ABI}")
  message(STATUS "Set _GLIBCXX_USE_CXX11_ABI=${OUTPUT_GNU_ABI}")
endif()

# Pybind11
add_subdirectory(external/pybind11)
add_subdirectory(external/magic_enum)
include_directories(external/pybind11/include)
include_directories(external/magic_enum/include)

# cereal
set(JUST_INSTALL_CEREAL ON)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/external/cereal")

# Pybind11_log and spdlog
include_directories(external/pybind11_log/include)
add_subdirectory(external/spdlog)

# json
add_subdirectory(external/json)
include_directories(external/json/include)

# yaml-cpp
set(YAML_BUILD_SHARED_LIBS ON)
add_subdirectory(external/yaml-cpp)
include_directories(external/yaml-cpp/include)
set(YAML_CPP_LIB_DIR "${CMAKE_BINARY_DIR}/external/yaml-cpp")

# GHL
set(GHL_BINDINGS ON)
set(GHL_SERIALIZATION ON)
add_subdirectory(external/graph-hook-library)
set(GHL_CPP_LIB_DIR "${CMAKE_BINARY_DIR}/external/graph-hook-library")

if(DEFINED ENV{VIRTUAL_ENV})
  include_directories("$ENV{VIRTUAL_ENV}/include")
  link_directories("$ENV{VIRTUAL_ENV}/lib")
  set(CMAKE_PREFIX_PATH "$ENV{VIRTUAL_ENV}")
endif()

if(CHECK_UNWANTED_INCLUDES)
  add_custom_target(check_includes ALL
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/cmake/header_lint.sh
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/
    COMMENT "Checking for unwanted includes..."
  )
endif()

add_subdirectory(src/cpp)
include_directories(SYSTEM src/cpp)
