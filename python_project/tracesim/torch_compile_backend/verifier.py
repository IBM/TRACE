# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
import tracesim.ghl_bindings as ghlb
import tracesim.logging.logging as logging


def get_resource_list(node_dict):
    if node_dict["node_type"] == "Job":
        return [node_dict["resource"]]
    elif node_dict["node_type"] == "TransferJob":
        return [node_dict["resource_src"], node_dict["resource_sink"]]
    else:
        return []


def verify_job_graph(graph):
    """
    Verify the correctness of a scheduled job graph with respect to resource usage
    and memory dependencies. We do not model capacities!

    This function checks that:
      1. No two jobs occupy the same resource simultaneously (resource contention),
         considering pipelined reuse via `next_job_offset`.
      2. Jobs have access to the expected outputs of their parent jobs (memory overwrite).

    Resources and memory are tracked separately:
      - `resource_occupancy`: physical resource usage
      - `memory_occupancy`: logical data persistence

    Returns
    -------
    tuple[list[tuple], list[tuple]]
        - `errors_occupancy`: list of resource contention issues
          (job, resource, holder, time)
        - `errors_overwrite`: list of memory overwrite issues
          (job, expected_parent, found_parent, resource, time)

    Notes
    -----
    Jobs with no resources are ignored (IO Nodes). Jobs starting and ending at the same time
    are skipped from occupancy checks to avoid false contention.
    """
    vertices = ghlb.vertices(graph)
    time_map = defaultdict(lambda: {"in": set(), "out": set()})
    resource_map = {}
    logging.info("Verifying schedule...")

    for v in vertices:
        node = ghlb.get_vertex(v, graph)
        node_dict = node.dict()
        resources = get_resource_list(node_dict)

        # If it does not occupy resources, we do not care
        if not resources:
            continue

        start = node.startTime()
        end = min(node.endTime(), start + node_dict["next_job_offset"])

        time_map[start]["in"].add(v)
        # Earliest time at which this node's resource can serve another job
        # captures pipelining
        time_map[end]["out"].add(v)
        resource_map[v] = resources

    expected_in_memory = {}
    for v in vertices:
        parents = [ghlb.source(edge, graph) for edge in graph.in_edges(v)]
        expected_in_memory[v] = {}
        for parent in parents:
            resources = get_resource_list(ghlb.get_vertex(parent, graph).dict())
            if resources:
                expected_in_memory[v][parent] = resources[-1]

    resource_occupancy = {}
    # Model memory separately, as resources can be pipelined
    memory_occupancy = {}
    issues = 0
    errors_overwrite = []
    errors_occupancy = []
    for time in sorted(time_map):
        # For all nodes starting at time, check if they expected memory is still intact and available.
        for v in time_map[time]["in"]:
            for expected_node, resource in expected_in_memory[v].items():
                if memory_occupancy.get(resource) != expected_node:
                    # If the expected node starts at this time step, we ignore the overwrite.
                    # Is possible for synchronous nodes
                    if (
                        expected_node not in time_map[time]["in"]
                        or resource not in resource_map[expected_node]
                    ):
                        errors_overwrite.append(
                            (v, expected_node, memory_occupancy.get(resource), resource, time)
                        )

        # For all outgoing nodes, remove resource occupancy
        for v in time_map[time]["out"]:
            for resource in resource_map[v]:
                resource_occupancy.pop(resource, None)

        # For all incoming nodes, occupy resource and memory
        for v in time_map[time]["in"]:
            for resource in resource_map[v]:
                # Some jobs may start and end at the same time so they should not be considered for contention (?)
                if v in time_map[time]["out"]:
                    continue
                if resource in resource_occupancy:
                    errors_occupancy.append((v, resource, resource_occupancy[resource], time))
                resource_occupancy[resource] = v
            # We do not check for overwrites here
            # and only occupy the resources that are written to
            memory_occupancy[resource_map[v][-1]] = v

    issues = len(errors_occupancy) + len(errors_overwrite)
    if issues:
        logging.error(f"Verification failed with {issues} issues:")

        # Issues with occupancy may also lead to over write issues
        logging.error(f"{len(errors_occupancy)} resource contention issues:")
        for v, res, hold, t in errors_occupancy:
            logging.error(
                f"  - Resource {res} occupied by {hold} when requested for Job {v} (time={t})"
            )

        logging.error(f"{len(errors_overwrite)} memory overwrite issues:")
        for v, exp, found, res, t in errors_overwrite:
            logging.error(f"  - Job {v} expected {exp} at {res} but found {found} (time={t})")
    else:
        logging.info("Verification Successful")

    return errors_occupancy, errors_overwrite
