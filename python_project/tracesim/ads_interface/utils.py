# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0


def remove_spaces(file_name):  # Remove all lines and overwrite the file
    with open(file_name, "r") as f:
        lines = f.readlines()
    lines = [line.replace(" ", "") for line in lines]
    with open(file_name, "w") as f:
        f.writelines(lines)
