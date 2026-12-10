# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_library(jobs job.cpp job_bindings.cpp)

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
    target_link_libraries(jobs PRIVATE Boost::${a_lib})
endforeach()

target_link_libraries(jobs PRIVATE spdlog::spdlog ghl::ghl)

if(PRECOMPILE)
    target_precompile_headers(jobs REUSE_FROM pch)
endif()