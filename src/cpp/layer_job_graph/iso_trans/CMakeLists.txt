# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

set(EXTERNAL_ISO_TRANS_SOURCES "" CACHE PATH "External transformations and isomorphisms")
message("EXTERNAL_ISO_TRANS_SOURCES ${EXTERNAL_ISO_TRANS_SOURCES}")

set(ISO_TRANS_PATHS
    "${CMAKE_CURRENT_SOURCE_DIR}/isomorphisms/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/transformations/*.cpp"
)
if(EXTERNAL_ISO_TRANS_SOURCES)
    file(GLOB EXTERNAL_ISOMORPHISMS CONFIGURE_DEPENDS
        "${EXTERNAL_ISO_TRANS_SOURCES}/isomorphisms/*.cpp"
    )
    file(GLOB EXTERNAL_TRANSFORMATIONS CONFIGURE_DEPENDS
        "${EXTERNAL_ISO_TRANS_SOURCES}/transformations/*.cpp"
    )
endif()

foreach(src IN LISTS EXTERNAL_ISOMORPHISMS)
    get_filename_component(name "${src}" NAME)
    message("src ${src}")
    set(dst "${CMAKE_CURRENT_SOURCE_DIR}/isomorphisms/${name}")
    message("dst ${dst}")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E create_symlink
        "${src}"
        "${dst}"
    )

    list(APPEND LINKED_CPP_FILES "${dst}")
endforeach()


foreach(src IN LISTS EXTERNAL_TRANSFORMATIONS)
    get_filename_component(name "${src}" NAME)
    set(dst "${CMAKE_CURRENT_SOURCE_DIR}/transformations/${name}")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E create_symlink
        "${src}"
        "${dst}"
    )
    list(APPEND LINKED_CPP_FILES "${dst}")
endforeach()

file(GLOB_RECURSE ISO_TRANS_SOURCES CONFIGURE_DEPENDS ${ISO_TRANS_PATHS})
add_library(
    layer_job_graph_transformations
    ${ISO_TRANS_SOURCES}
    iso_trans_bindings.cpp
)

foreach(a_lib ${BOOST_INCLUDE_LIBRARIES})
    target_link_libraries(layer_job_graph_transformations PRIVATE Boost::${a_lib})
endforeach()

target_link_libraries(layer_job_graph_transformations PRIVATE spdlog::spdlog ghl::ghl)

if(PRECOMPILE)
    target_precompile_headers(layer_job_graph_transformations REUSE_FROM pch)
endif()
