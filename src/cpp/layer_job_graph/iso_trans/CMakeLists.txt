# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The "isomorphisms" and "transformations" directories of EXTERNAL_ISO_TRANS_SOURCES may contain
# subdirectories (e.g. common/); their .cpp and .h files are linked at the same relative path.
set(EXTERNAL_ISO_TRANS_SOURCES "" CACHE PATH "External transformations and isomorphisms")
message("EXTERNAL_ISO_TRANS_SOURCES ${EXTERNAL_ISO_TRANS_SOURCES}")

set(ISO_TRANS_PATHS
    "${CMAKE_CURRENT_SOURCE_DIR}/isomorphisms/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/transformations/*.cpp"
)
if(EXTERNAL_ISO_TRANS_SOURCES)
    if(NOT IS_DIRECTORY "${EXTERNAL_ISO_TRANS_SOURCES}")
        message(FATAL_ERROR "EXTERNAL_ISO_TRANS_SOURCES is not a directory: ${EXTERNAL_ISO_TRANS_SOURCES}")
    endif()
    foreach(kind IN ITEMS isomorphisms transformations)
        file(GLOB_RECURSE external_files CONFIGURE_DEPENDS
            RELATIVE "${EXTERNAL_ISO_TRANS_SOURCES}/${kind}"
            "${EXTERNAL_ISO_TRANS_SOURCES}/${kind}/*.cpp"
            "${EXTERNAL_ISO_TRANS_SOURCES}/${kind}/*.h"
        )
        foreach(rel IN LISTS external_files)
            set(src "${EXTERNAL_ISO_TRANS_SOURCES}/${kind}/${rel}")
            set(dst "${CMAKE_CURRENT_SOURCE_DIR}/${kind}/${rel}")
            get_filename_component(dst_dir "${dst}" DIRECTORY)
            file(MAKE_DIRECTORY "${dst_dir}")
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E create_symlink
                "${src}"
                "${dst}"
            )
            list(APPEND LINKED_CPP_FILES "${dst}")
        endforeach()
    endforeach()
endif()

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
