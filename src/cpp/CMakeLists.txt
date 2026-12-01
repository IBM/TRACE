# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(utils)
add_subdirectory(aten)
add_subdirectory(jobs)
add_subdirectory(layer_job_graph)
add_subdirectory(layers)
add_subdirectory(system)
add_subdirectory(runtime)

pybind11_add_module(
  trace_bindings
  bindings.cpp
)

target_link_libraries(trace_bindings PRIVATE
  libaten jobs layers layer_job_graph system runtime spdlog::spdlog ghl::ghl yaml-cpp::yaml-cpp aten_pch)

set_target_properties(trace_bindings PROPERTIES
  BUILD_RPATH "${YAML_CPP_LIB_DIR};${GHL_CPP_LIB_DIR}"
  INSTALL_RPATH "${YAML_CPP_LIB_DIR};${GHL_CPP_LIB_DIR}"
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE
)
foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
  target_link_libraries(trace_bindings PRIVATE Boost::${a_lib})
endforeach()

if(PRECOMPILE)
  target_precompile_headers(trace_bindings REUSE_FROM pch)
endif()

if(APPLE)
  set_target_properties(trace_bindings PROPERTIES LINK_FLAGS "-undefined dynamic_lookup" SUFFIX ".so")
endif(APPLE)

install(TARGETS trace_bindings DESTINATION "tracesim")
# install(TARGETS trace_bindings DESTINATION "src/tracesim")
