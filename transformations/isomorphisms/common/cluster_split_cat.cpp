/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "cluster_split_cat.h"
#include "../../../../system/implementor.h"
#include "../../../../system/op.h"
#include "../../../../system/resource_node.h"
#include "../../../../system/system.h"
#include "../../../../utils/errors.h"
#include <boost/range/iterator_range.hpp>
#include <format>
#include <vector>

ClusterCatOp find_cluster_cat_op(const System &system) {
  std::vector<std::string>
      offers; // "<resource>.<op>" of every op of type `cat`
  std::string mapping;
  const auto &g = system.graph()->graph();
  for (const auto &v : boost::make_iterator_range(boost::vertices(g))) {
    auto resource = std::dynamic_pointer_cast<ResourceNode>(g[v]);
    if (resource == nullptr)
      continue;
    for (const auto &op : resource->ops())
      if (op->type() == "cat") {
        offers.push_back(
            std::format("{}.{}", resource->name(true), op->name()));
        mapping = op->name();
      }
  }
  if (offers.empty())
    throw errors::Runtime("split_wide_mm_cluster: no resource of the system "
                          "offers an op of type 'cat'");
  if (offers.size() > 1) {
    std::string list;
    for (const std::string &offer : offers)
      list += (list.empty() ? "" : ", ") + offer;
    throw errors::Runtime(
        std::format("split_wide_mm_cluster: expected exactly one op of type "
                    "'cat' in one resource, found {}: {}",
                    offers.size(), list));
  }
  const auto implementor = system.ops().find(mapping);
  if (implementor == system.ops().end())
    throw errors::Key(std::format("split_wide_mm_cluster: op '{}' of type "
                                  "'cat' is not defined in the system ops",
                                  mapping));
  return {mapping, implementor->second->width()};
}
