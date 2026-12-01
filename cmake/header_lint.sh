#!/usr/bin/env bash

# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

# 1. Identify all headers
headers=$(find . -name '*.h' -not \( -path "./utils/forward_decl/*" -o -path "./generic_graph/*" \) -o -name '*.hpp' -o -name '*.inl')

ERROR_FOUND=0
# Ignore lines containing these strings
ignore_string="ignore-unwanted-unused|base_node|primitive_edge"
for h in $headers; do
    # 2. Check if this header 'h' has a forbidden include
    forbidden_includes=$(grep -E '#include.*?(generic_graph|boost|pybind11|ATen)/' "$h" 2>/dev/null | grep -v -E "$ignore_string")

    # If we have none, move on
    if [ -z "$forbidden_includes" ]; then
        continue
    fi

    # 3. Check if 'h' is included by another header
    #    We'll search in all the headers for a line #include "h" or #include <h>
    #    This is a naive approach that just checks the filename substring.
    #    If you have specialized include path logic (subdirs, quotes vs. angle brackets, etc.),
    #    you may need to refine this.
    included_by_header=$(grep -l -E "#include.*$(basename $h)" $headers 2>/dev/null |
        grep -v "$h") # exclude itself from the results

    # If 'included_by_header' is not empty, it means at least one header includes 'h'
    if [ -n "$included_by_header" ]; then
        echo "Error: '$h' is included by another header, yet it has forbidden includes:"
        echo "$forbidden_includes"
        echo "Included by these headers:"
        echo "$included_by_header"
        # ERROR_FOUND=1
    fi
done

exit $ERROR_FOUND
