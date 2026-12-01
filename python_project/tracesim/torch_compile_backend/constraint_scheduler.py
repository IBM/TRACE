# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

from functools import reduce
import tracesim.logging.logging as logging
import operator
import tracesim.trace_bindings as traceb
from ortools.sat.python import cp_model


class ConstraintScheduler:
    """
    CP-SAT–based scheduler for layered job graphs.

    Builds and solves a constraint-programming model that assigns start
    times to all jobs while respecting dependency and resource constraints.
    If `memory_threshold` is None, the scheduler ignores memory usage and
    optimizes only for latency and resource feasibility. It also takes
    (in seconds) the maximum permissible solving time.
    """

    def __init__(self, layer_job_graph, memory_threshold=None, max_solve_time=None):
        self.base_graph = layer_job_graph

        self.mem_bound = memory_threshold
        self.max_solve_time = max_solve_time

        vertices = traceb.vertices(self.base_graph)
        self.durations = []
        self.earliest_start = [0] * len(vertices)
        self.costs = []
        self.children = []
        self.resource_capacities = {}
        # resource -> (job, demand)
        self.resource_nodes = {}

        self.atomic_edges = set()
        self.no_stage = set()

        for v in vertices:
            node = traceb.get_vertex(v, self.base_graph)
            node_dict = node.dict()

            resources = []
            match node_dict["node_type"]:
                case "Job":
                    self.durations.append(node_dict["latency"])
                    resources.append(node_dict["resource"])

                case "TransferJob":
                    self.durations.append(node_dict["latency"])
                    # Given we do this, we also end up modelling each interconnect occupancies as well.
                    resources.append(node_dict["resource_src"])
                    resources.append(node_dict["resource_sink"])

                case "GlobalIOLayer":
                    self.durations.append(0)
                    # We never want to stage at I/O nodes...ever
                    self.no_stage.add(v)

                case "VirtualNode":
                    self.durations.append(0)

                case _:
                    raise TypeError(f"Node type {node_dict['node_type']} not recognized!")

            self.costs.append(sum(reduce(operator.mul, row, 1) for row in node.tensorSizes()))

            # capture resource demands and capacities
            for resource in resources:
                if resource != "None":
                    if resource not in self.resource_capacities:
                        self.resource_capacities[resource] = 1
                        self.resource_nodes[resource] = []

                    # For now, each node has a demand of exactly one,
                    # this enforces no overlap if resource capacity is 1
                    self.resource_nodes[resource].append((v, 1))

            children = []
            for edge in self.base_graph.out_edges(v):
                child = traceb.target(edge, self.base_graph)
                children.append(child)

                if node_dict["node_type"] == "Job":
                    next_job_offset = node_dict["next_job_offset"]

                    dependency = traceb.get_edge(edge, self.base_graph)
                    dep_type = dependency.schedulingDependencyType()
                    if dep_type == traceb.SchedulingDependencyType.SYNCHRONOUS:
                        next_job_offset = 0
                    elif dep_type == traceb.SchedulingDependencyType.ATOMIC:
                        self.atomic_edges.add((v, child))

                    self.earliest_start[child] = min(
                        self.durations[v], max(self.earliest_start[child], next_job_offset)
                    )
            self.children.append(children)

        self.times = [None] * len(self.durations)
        self.horizon = sum(self.durations)

    def schedule(self):
        model = cp_model.CpModel()
        if self.mem_bound is not None:
            logging.debug(f"Scheduling graph with bound {self.mem_bound} elements...")

        n_nodes = len(self.durations)
        horizon = self.horizon

        # Domains
        time_domain = (0, horizon)
        slack_time_domain = (-horizon, horizon)

        # s_i variables
        starts = [model.NewIntVar(*time_domain, f"start_{i}") for i in range(n_nodes)]

        # s_c >= s_i + early_i for all c in children_i
        for parent in range(n_nodes):
            for child in self.children[parent]:
                # Absolutely no staging/waiting at atomic edges
                if (parent, child) in self.atomic_edges:
                    model.Add(starts[child] == starts[parent] + self.earliest_start[child])
                else:
                    model.Add(starts[child] >= starts[parent] + self.earliest_start[child])

        # Emulate cumulative constraint
        is_slack = {}
        slack_durations = {}
        slack_intervals = []
        demands = []

        for parent in range(n_nodes):
            is_slack[parent] = model.NewBoolVar(f"is_slack_{parent}")
            slack_durations[parent] = model.NewIntVar(*slack_time_domain, f"slack_dur_{parent}")

            if not self.children[parent] or parent in self.no_stage:
                model.Add(is_slack[parent] == 0)
                model.Add(slack_durations[parent] == 0)
                continue

            # Compute max of children start times
            child_starts = [starts[child] for child in self.children[parent]]
            max_child_start = model.NewIntVar(*time_domain, f"max_child_start_{parent}")
            model.AddMaxEquality(max_child_start, child_starts)

            slack_start = model.NewIntVar(*time_domain, f"slack_start_{parent}")
            model.Add(slack_start == starts[parent] + self.durations[parent])

            model.Add(slack_durations[parent] == max_child_start - slack_start)

            model.Add(slack_durations[parent] > 0).OnlyEnforceIf(is_slack[parent])
            model.Add(slack_durations[parent] <= 0).OnlyEnforceIf(is_slack[parent].Not())

            # Optional interval (start, duration, end)
            slack_end = model.NewIntVar(*time_domain, f"slack_end_{parent}")
            model.Add(slack_end == slack_start + slack_durations[parent])
            interval = model.NewOptionalIntervalVar(
                slack_start,
                slack_durations[parent],
                slack_end,
                is_slack[parent],
                f"slack_interval_{parent}",
            )

            slack_intervals.append(interval)
            demands.append(self.costs[parent])

        # Add cumulative memory constraint
        # We also may not have a memory bound requirement
        if self.mem_bound is not None and slack_intervals:
            model.AddCumulative(slack_intervals, demands, self.mem_bound)

        # Add cumulative resource usage constraint, prevents contention
        for resource, capacity in self.resource_capacities.items():
            intervals_for_resource = []
            resource_demands = []
            for v, demand in self.resource_nodes[resource]:
                total_duration = model.NewIntVar(*time_domain, f"occupancy_duration_{v}")
                # Depending on whether we have an external shared memory,
                # we need to block the whose resource for however long it stages for (if at all)
                # In the case we have a non resource specific memory, we SHOULD remove this constraint
                # because it is a very strict constraint and increases the solver complexity by a significant amount.
                model.Add(total_duration == self.durations[v] + slack_durations[v]).OnlyEnforceIf(
                    is_slack[v]
                )
                model.Add(total_duration == self.durations[v]).OnlyEnforceIf(is_slack[v].Not())

                end = model.NewIntVar(*time_domain, f"occupancy_end_{v}")
                model.Add(end == starts[v] + total_duration)

                occupancy_interval = model.NewIntervalVar(
                    starts[v],
                    total_duration,
                    end,
                    f"duration_interval_{v}",
                )
                intervals_for_resource.append(occupancy_interval)
                resource_demands.append(demand)

            model.AddCumulative(intervals_for_resource, resource_demands, capacity)

        # Objective: minimize last start time -> minimizes full graph latency,
        # need to extend if we can have multiple disjointed outputs.
        model.Minimize(starts[-1])

        # Solve
        solver = cp_model.CpSolver()
        if self.max_solve_time:
            solver.parameters.max_time_in_seconds = self.max_solve_time
        status = solver.Solve(model)

        match status:
            case cp_model.OPTIMAL:
                logging.debug(f"Found optimal schedule with end: {solver.ObjectiveValue()}")
            case cp_model.FEASIBLE:
                logging.debug(f"Found feasible schedule with end: {solver.ObjectiveValue()}")
            case cp_model.INFEASIBLE:
                logging.error("No feasible schedule found.")
                return 1
            case _:
                logging.error("Something else went wrong, possibly model error.")
                return 2

        for i in range(n_nodes):
            s = solver.Value(starts[i])
            self.times[i] = s
            logging.debug(f"Scheduled node {i} from start={s} to end={s + self.durations[i]}")
            node = traceb.get_vertex(i, self.base_graph)
            node.startTime(s)
            node.endTime(s + self.durations[i])

        return 0

    def find_minimum_within_bound(self):
        """
        For a given graph, perform a binary search to find the minimum staging
        memory bound that yields a feasible schedule. This may take long since it
        runs multiple solver passes.
        """
        low = 0
        high = self.mem_bound
        best_bound = self.mem_bound

        while low <= high:
            mid = low + (high - low) // 2
            self.mem_bound = mid

            if self.schedule():
                low = mid + 1
            else:
                # If schedule() returns 0, success
                best_bound = mid
                high = mid - 1

        self.mem_bound = best_bound
        self.schedule()

        logging.debug(
            f"Scheduled graph with total latency {self.times[-1][1]} and peak memory {self.mem_bound}"
        )
