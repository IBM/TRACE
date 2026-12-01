# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

add_library(layers layer.cpp argument.cpp layer_bindings.cpp sym_dim.cpp)

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
    target_link_libraries(layers PRIVATE Boost::${a_lib})
endforeach()

target_link_libraries(layers PRIVATE spdlog::spdlog ghl::ghl)

if(PRECOMPILE)
    target_precompile_headers(layers REUSE_FROM pch)
endif()