# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import yaml
from tracesim import trace_bindings as traceb
from tracesim.yaml_parser.utils import UniqueKeyLoader


def construct_io_vertex(id, vertex_dict, system: traceb.System = None):
    return {
        "cls": traceb.GlobalIOLayer(
            id=id,
            name=vertex_dict["name"],
            tensor_sizes=vertex_dict["tensor_size"],
            is_input=vertex_dict["is_input"],
            list=False,
        ),
        "deps": vertex_dict["deps"],
        "rev_deps": vertex_dict["rev_deps"],
    }


def construct_layer_vertex(id, vertex_dict, system: traceb.System = None):
    return {
        "cls": traceb.VirtualNode(
            id=id,
            op_name=vertex_dict["op_name"],
            mapping=vertex_dict["mapping"],
            input_arguments=vertex_dict["input_arguments"],
            tensor_sizes=[vertex_dict["tensor_size"]],
        ),
        "deps": vertex_dict.get("deps", []),
        "rev_deps": vertex_dict.get("rev_deps", []),
    }


def construct_job_vertex(id, vertex_dict, system: traceb.System = None):
    assert vertex_dict["type"] in traceb.job_type.__entries
    job_type = traceb.job_type.__entries[vertex_dict["type"]][0]
    job_name = vertex_dict["name"]
    width = vertex_dict["width"]
    start_time = vertex_dict.get("start_time", -1)
    stop_time = vertex_dict.get("stop_time", -1)
    resource = system.getResource(vertex_dict["resource"]) if system is not None else None
    if job_type == traceb.job_type.transfer:
        if vertex_dict["resource_src"] is not None and system is not None:
            source_resource, source_port = vertex_dict["resource_src"].rsplit(".", 1)
            dest_resource, dest_port = vertex_dict["resource_sink"].rsplit(".", 1)
            has_src_dest = True
        else:
            has_src_dest = False
        return {
            "cls": traceb.TransferJob(
                id=id,
                name=job_name,
                width=width,
                start_time=start_time,
                stop_time=stop_time,
                resource=resource,
                resource_src=(
                    getattr(system.getResource(source_resource), source_port)()
                    if has_src_dest
                    else None
                ),
                resource_sink=(
                    getattr(system.getResource(dest_resource), dest_port)()
                    if has_src_dest
                    else None
                ),
                source_coords=None,
                sink_coords=None,
                tensor_sizes=[vertex_dict["tensor_sizes"]],
                path=None,
            ),
            "resource": vertex_dict["resource"],
            "resource_src": vertex_dict["resource_src"],
            "resource_sink": vertex_dict["resource_sink"],
            "source_coords": vertex_dict["source_coords"],
            "sink_coords": vertex_dict["sink_coords"],
            "deps": vertex_dict["deps"],
            "rev_deps": vertex_dict["rev_deps"],
        }
    else:
        return {
            "cls": traceb.Job(
                id=id,
                name=job_name,
                type=job_type,
                width=width,
                start_time=start_time,
                stop_time=stop_time,
                resource=resource,
                op_name=traceb.normalize_aten_op_name(job_type),
                input_arguments=vertex_dict["input_arguments"],
                tensor_size=vertex_dict["tensor_size"],
            ),
            "resource": vertex_dict["resource"],
            "deps": vertex_dict["deps"],
            "rev_deps": vertex_dict["rev_deps"],
        }


def construct_vertex(id, vertex_dict, system: traceb.System = None):
    if vertex_dict["node_type"] == "GlobalIOLayer":
        return construct_io_vertex(id, vertex_dict, system)
    elif vertex_dict["node_type"] == "VirtualNode":
        return construct_layer_vertex(id, vertex_dict, system)
    elif vertex_dict["node_type"] == "Job":
        return construct_job_vertex(id, vertex_dict, system)


def write_jobs_yaml(file_path: str, graph: traceb.LayerJobGraph):
    job_dicts = {}
    jobs = [traceb.get_vertex(vertex, graph) for vertex in traceb.vertices(graph)]
    for job in jobs:
        job_dict = job.dict()
        job_dict["deps"] = [e.m_source for e in graph.in_edges(job.id())]
        job_dict["rev_deps"] = [e.m_target for e in graph.out_edges(job.id())]
        job_dicts[job_dict.pop("id")] = job_dict
    with open(file_path, "w") as f:
        yaml.dump(job_dicts, f)


def parse_jobs_yaml(file_path: str, system: traceb.System = None) -> traceb.LayerJobGraph:
    job_map = {}
    with open(file_path, "r") as f:
        loaded_yaml = yaml.load(f, UniqueKeyLoader)
        for key, value in loaded_yaml.items():
            if value is not None:
                job_map[key] = value

    jobs = []

    for job_id, job_information in job_map.items():
        jobs.append(construct_vertex(job_id, job_information, system))

    edge_descriptors = []
    for job in jobs:
        for dependency_id in job["deps"]:
            edge_descriptors.append(
                traceb.EdgeDescriptor(
                    in_vertex=dependency_id,
                    out_vertex=job["cls"].id(),
                    properties=traceb.Dependency(),
                )
            )

    graph = traceb.LayerJobGraph([job["cls"] for job in jobs], edge_descriptors, system)
    return graph
