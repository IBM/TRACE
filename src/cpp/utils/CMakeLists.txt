# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

if(PRECOMPILE)
  add_library(pch ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/pch.cpp)

  foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
    target_link_libraries(pch PRIVATE Boost::${a_lib})
  endforeach()

  target_link_libraries(pch PRIVATE ghl::ghl)
  target_precompile_headers(pch
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/boost_pch.h
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/pybind11_pch.h
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/ghl_pch.h
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/cereal.h
  )
endif()

add_library(aten_pch ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/aten_pch.cpp)
target_compile_features(aten_pch PRIVATE cxx_std_14)
execute_process(COMMAND bash -c "find ${TORCH_LIB_DIR}/ -iname '*.so' | tr '\n' ' '" OUTPUT_VARIABLE rv)
string(REGEX REPLACE "(.*) $" "\\1" rv "${rv}")
string(REPLACE " " ";" TORCH_LIBRARIES ${rv})

foreach(value IN LISTS TORCH_LIBRARIES)
  message(STATUS "Linking pytorch lib: ${value}")
endforeach()

target_link_libraries(aten_pch "${TORCH_LIBRARIES}")

if(APPLE)
  set_target_properties(aten_pch PROPERTIES LINK_FLAGS "-undefined dynamic_lookup" SUFFIX ".so")
endif(APPLE)

target_precompile_headers(aten_pch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/forward_decl/aten_pch.h)