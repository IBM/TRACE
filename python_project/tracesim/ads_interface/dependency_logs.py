# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import re
from dataclasses import asdict
from tracesim.ads_interface.dataclasses import Job
from tracesim.ads_interface.utils import remove_spaces
import copy
import yaml

r = {
    "id": 1,
    "Type": 2,
    "dataSize": 3,
    "tDeps": 4,
    "tWait": 5,
    "tStart": 6,
    "tEnd": 7,
    "LiD": 8,
    "Batch": 9,
    "Token": 10,
    "Task": 11,
    "JobInfo": 12,
    "DataInfo": 13,
    "LocInfo": 14,
    "Dependencies": 15,
    "RDependencies": 16,
}


def ringjob_type(job_dict):
    return "in" if len(eval(job_dict["Dependencies"])) == 0 else "out"


# Job types
type_dict = {
    "RINGJOB": lambda job_dict: (
        "memory_read" if ringjob_type(job_dict) == "in" else "memory_write"
    ),
    "LOAD": lambda _: "memory_read",
    "SFU_LOAD": lambda _: "memory_read",
    "memory_read": lambda _: "memory_read",
    "STORE": lambda _: "memory_write",
    "SFU_STORE": lambda _: "memory_write",
    "memory_write": lambda _: "memory_write",
    "MESH_SEND": lambda _: "transfer",
    "transfer": lambda _: "transfer",
    "VMM": lambda _: "vmm",
    "NORM_xtra": lambda _: "affine",
    "RELU": lambda _: "relu",
    "TRANSFEROUT": lambda _: "ignore",
    "TRANSFERIN": lambda _: "ignore",
    "MESH_RCV": lambda _: "ignore",
    "NoOp": lambda _: "ignore",
}

jobs = []
id_to_idx = {}
no_op_job_ids = []
no_dep_job_indices = []
unscheduled_indexes = []
curr_id = 0
key_job = ""


def get_resource(job_dict):
    global key_job
    resource = "fabric0"
    job_type = job_dict["Type"]
    if "VMM" in job_type or "VMM" in key_job:
        resource += ".tile" + re.match(r"F(\d)", job_dict["LocInfo"]).group(1)
        if "before" in key_job:
            resource += ".I_xb"
        elif "after" in key_job:
            resource += ".O_xb"
        else:
            resource += ".xb0.tile_vmm"
    elif "MESH" in job_type:
        resource += ".fabric_bus"
    else:
        resource += ".DN0"
        if job_dict["Type"] == "RINGJOB":
            if ringjob_type(job_dict) == "in":
                resource += ".DRAM0.dram_read"
            else:
                resource += ".DRAM0.dram_write"
        elif "memory_read" in type_dict[job_dict["Type"]](job_dict):
            resource += ".DN_memory0.scratchpad_access"
        elif "memory_write" in type_dict[job_dict["Type"]](job_dict):
            resource += ".DN_memory0.scratchpad_access"
        elif "transfer" in key_job:
            resource += ".DN_bus0"
        elif "relu" in type_dict[job_dict["Type"]](job_dict):
            resource += ".DN_dpu_standard0.dpu_relu"
        elif "affine" in type_dict[job_dict["Type"]](job_dict):
            resource += ".DN_dpu_affine0.dpu_affine"
    key_job = ""
    return resource


def row_to_dict(row):
    job_dict = {}
    for key, idx in r.items():
        job_dict[key] = row[idx]
    return job_dict


def extra_job(job_dict, job_type):
    new_job_dict = dict(job_dict)
    new_job_dict["Type"] = job_type
    return new_job_dict


def needs_transfer_before(job_dict):
    global key_job
    if (job_dict["Type"] == "RINGJOB" and ringjob_type(job_dict) == "out") or (
        job_dict["Type"] in ["VMM", "NORM_xtra", "RELU"]
    ):
        key_job = job_dict["Type"] + "_transfer_before"
        return True
    return False


def needs_transfer_after(job_dict):
    global key_job
    if (job_dict["Type"] == "RINGJOB" and ringjob_type(job_dict) == "in") or (
        job_dict["Type"] in ["VMM", "NORM_xtra", "RELU"]
    ):
        key_job = job_dict["Type"] + "_transfer_after"
        return True
    return False


def needs_memory_read_before(job_dict):
    if job_dict["Type"] == "RINGJOB" and ringjob_type(job_dict) == "out":
        return True
    return False


def needs_memory_write_after(job_dict):
    if job_dict["Type"] == "RINGJOB" and ringjob_type(job_dict) == "in":
        return True
    return False


def construct_job(job_dict, parent_id):
    global curr_id
    if re.search("NoOp", job_dict["Type"]):
        job_dict["Type"] = "NoOp"
    elif x := re.search(r"SFU_COMPUTE\((.*?)\)", job_dict["Type"]):
        job_dict["Type"] = x.group(1)
    elif x := re.search(r"SFU_(LOAD|STORE)", job_dict["Type"]):
        job_dict["Type"] = x.group(0)
    job_type = type_dict[job_dict["Type"]](job_dict)
    if job_type == "ignore":
        return
    job_dict["resource"] = get_resource(job_dict)
    if needs_memory_read_before(job_dict):
        construct_job(extra_job(copy.deepcopy(job_dict), "memory_read"), parent_id)
        parent_id = jobs[-1].id
    if needs_transfer_before(job_dict):
        construct_job(extra_job(copy.deepcopy(job_dict), "transfer"), parent_id)
        parent_id = jobs[-1].id
    jobs.append(
        Job(
            name=job_dict["Type"],
            id=curr_id,
            type=job_type,
            node_type="Job",
            width=int(job_dict["dataSize"]),
            start_time=-1,
            stop_time=-1,
            deps=[parent_id] if parent_id != -1 else [],
            rev_deps=[],
            resource=job_dict["resource"],
            resource_src=None,
            resource_sink=None,
            source_coords=None,
            sink_coords=None,
        )
    )
    curr_id += 1
    if needs_transfer_after(job_dict):
        construct_job(extra_job(copy.deepcopy(job_dict), "transfer"), jobs[-1].id)
    if needs_memory_write_after(job_dict):
        construct_job(extra_job(copy.deepcopy(job_dict), "memory_write"), jobs[-1].id)
    return jobs[-1]


def add_job_and_iterate_deps(data, parent_id, index):
    job_dict = row_to_dict(data.loc[index])
    job = construct_job(job_dict, parent_id)
    for dep_idx in eval(job_dict["RDependencies"]):
        new_parent_id = job.id if job else parent_id
        add_job_and_iterate_deps(data, new_parent_id, id_to_idx[dep_idx])


def convert_dependency_job_list_to_yaml(input_file_path: str, output_yaml_path: str) -> None:
    remove_spaces(input_file_path)
    data = pd.read_csv(input_file_path, header=None, sep=";")
    data = data.drop(0)  # First index is the header, so drop it

    # Find jobs with no dependencies, and build up the id_to_idx map
    for index, row in data.iterrows():
        id_to_idx[eval(row[r["id"]])] = index
        unscheduled_indexes.append(index)
        if len(eval(row[r["Dependencies"]])) == 0:
            no_dep_job_indices.append(index)

    # Iterate over jobs with no dependencies, add them, and recurse into their dependencies
    for index in no_dep_job_indices:
        add_job_and_iterate_deps(data, -1, index)
    for job in jobs:
        for dep in job.deps:
            jobs[dep].rev_deps.append(job.id)
    with open(output_yaml_path, "w") as f:
        f.writelines("---\njobs:\n")
        unique_job_names = []
        for job in jobs:
            base_job_name = copy.deepcopy(job.name)
            idx = 1
            while job.name in unique_job_names:
                job.name = base_job_name + "_" + str(idx)
                idx += 1

            unique_job_names.append(job.name)
            d = {job.id: asdict(job)}
            f.writelines(yaml.dump(d))
