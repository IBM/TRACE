# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_library(
  runtime
  BareBonesScheduler.cpp
  ConflictAwareScheduler.cpp
  SchedulingEdgesScheduler.cpp
  PerformanceLogger.cpp
  runtime_bindings.cpp
  pathfinder.cpp
)

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
  target_link_libraries(runtime PRIVATE Boost::${a_lib})
endforeach()

target_link_libraries(runtime PRIVATE spdlog::spdlog ghl::ghl)

if(PRECOMPILE)
  target_precompile_headers(runtime REUSE_FROM pch)
endif()