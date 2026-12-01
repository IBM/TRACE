# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field


@dataclass
class Job:
    # 'Required' attributes.
    name: str
    id: int
    node_type: str
    type: str
    width: int
    start_time: int
    stop_time: int
    deps: list
    rev_deps: list[int]
    resource: str
    # 'Optional' attributes (for transfer jobs).
    resource_src: str = ""
    resource_sink: str = ""
    input_arguments: dict = field(default_factory=lambda: {})
    tensor_size: list = field(default_factory=lambda: [])
    source_coords: str = ""
    sink_coords: str = ""
