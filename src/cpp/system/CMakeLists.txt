# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_library(
  system
  resource_node.cpp
  edge.cpp
  op.cpp
  implementor.cpp
  system.cpp
  verify.cpp
  system_bindings.cpp
  system_serialization.cpp
)

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
  target_link_libraries(system PRIVATE Boost::${a_lib})
endforeach()

target_link_libraries(system PRIVATE spdlog::spdlog ghl::ghl)

if(PRECOMPILE)
  target_precompile_headers(system REUSE_FROM pch)
endif()