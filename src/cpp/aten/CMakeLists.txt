# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_library(libaten aten.cpp aten_bindings.cpp)

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
    target_link_libraries(libaten PRIVATE Boost::${a_lib})
endforeach()

if(PRECOMPILE)
    target_precompile_headers(libaten REUSE_FROM aten_pch)
endif()