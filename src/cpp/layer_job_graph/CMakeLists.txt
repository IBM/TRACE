# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(iso_trans)
add_library(layer_job_graph edge.cpp layer_job_graph.cpp execute.cpp placement.cpp layer_job_graph_bindings.cpp)
target_link_libraries(layer_job_graph PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,layer_job_graph_transformations>")

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
    target_link_libraries(layer_job_graph PRIVATE Boost::${a_lib})
endforeach()

target_link_libraries(layer_job_graph PRIVATE spdlog::spdlog ghl::ghl)

if(PRECOMPILE)
    target_precompile_headers(layer_job_graph REUSE_FROM pch)
endif()
