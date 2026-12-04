/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "cluster_split_l.h"
#include "../../../../system/op.h"
#include "../../../../system/resource_node.h"
#include "../../../../system/system.h"
#include <boost/range/iterator_range.hpp>
#include <vector>

int select_tiling_leaf_config(int cluster_n, int cluster_m, int num_clusters) {
  std::vector<int> leaf_config_options{1};
  if (num_clusters * 2 >= cluster_n && cluster_m >= 8)
    leaf_config_options.push_back(2);
  if (num_clusters >= cluster_n && cluster_m >= 16)
    leaf_config_options.push_back(4);
  return leaf_config_options.back();
}

int compute_tiling_leaf_config(int rows, int columns, int num_clusters) {
  const int cluster_n = (rows + kLeafOutputWidth - 1) / kLeafOutputWidth;
  const int cluster_m = (columns + kLeafOutputWidth - 1) / kLeafOutputWidth;
  return select_tiling_leaf_config(cluster_n, cluster_m, num_clusters);
}

int compute_tiling_slices(int rows, int columns, int num_clusters) {
  const int cluster_n = (rows + kLeafOutputWidth - 1) / kLeafOutputWidth;
  return (cluster_n * compute_tiling_leaf_config(rows, columns, num_clusters) +
          3) /
         4;
}

int count_cluster_vmm_resources(const System &system) {
  int count = 0;
  const auto &g = system.graph()->graph();
  for (const auto &v : boost::make_iterator_range(boost::vertices(g))) {
    auto resource = std::dynamic_pointer_cast<ResourceNode>(g[v]);
    if (resource != nullptr) {
      for (const auto &op : resource->ops()) {
        if (op->name() == "cluster_vmm") {
          count++;
          break;
        }
      }
    }
  }
  return count;
}
