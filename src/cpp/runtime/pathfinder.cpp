/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#include "pathfinder.h"
#include <ghl/cereal/cereal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

int dx[] = {0, 0, 1, -1};
int dy[] = {1, -1, 0, 0};

void init_queue(Queue* q) {
  q->front = 0;
  q->rear = 0;
}

bool is_empty(Queue* q) {
  return q->front == q->rear;
}

void enqueue(Queue* q, NodePath node) {
  q->nodes[q->rear++] = node;
}

NodePath dequeue(Queue* q) {
  return q->nodes[q->front++];
}

bool is_valid(int x, int y, int rows, int cols) {
  return x >= 0 && x < rows && y >= 0 && y < cols;
}

bool is_blocked(NodePath blocked[], int blocked_size, int x, int y) {
  for (int i = 0; i < blocked_size; i++) {
    if (blocked[i].x == x && blocked[i].y == y)
      return true;
  }
  return false;
}

Path find_path_nodes_blocked(int rows, int cols, NodePath start, NodePath end, NodePath blocked[], int blocked_size) {
  Queue q;
  init_queue(&q);
  bool visited[rows][cols];
  memset(visited, false, sizeof(visited));
  enqueue(&q, start);
  visited[start.x][start.y] = true;
  Path paths[rows][cols];
  paths[start.x][start.y].size = 1;
  paths[start.x][start.y].path[0] = start;

  while (!is_empty(&q)) {
    NodePath current = dequeue(&q);
    if (current.x == end.x && current.y == end.y)
      return paths[current.x][current.y];
    for (int i = 0; i < 4; i++) {
      int nx = current.x + dx[i];
      int ny = current.y + dy[i];

      if (is_valid(nx, ny, rows, cols) && !visited[nx][ny] && !is_blocked(blocked, blocked_size, nx, ny)) {
        enqueue(&q, (NodePath){nx, ny});
        visited[nx][ny] = true;
        paths[nx][ny] = paths[current.x][current.y];
        paths[nx][ny].path[paths[nx][ny].size++] = (NodePath){nx, ny};
      }
    }
  }

  Path empty_path;
  empty_path.size = 0;
  return empty_path;
}

void store_path(AllPaths* all_paths, NodePath path[], int path_length) {
  if (all_paths->num_paths >= MAX_PATHS) {
    printf("Maximum number of paths reached!\n");
    return;
  }
  Path* current_path = &all_paths->paths[all_paths->num_paths];
  current_path->size = path_length;
  for (int i = 0; i < path_length; i++)
    current_path->path[i] = path[i];
  all_paths->num_paths++;
}

int get_interconnect_value(NodePath from, NodePath to) {
  if (from.x == to.x) {
    int col_min = std::min(from.y, to.y);
    return from.x * (3 - 1) + col_min;
  } else if (from.y == to.y) {
    int row_min = std::min(from.x, to.x);
    return 3 * (3 - 1) + from.y * (3 - 1) + row_min;
  }
  return -1;
}

std::vector<int> map_path_inteconnect(const Path& path) {
  std::vector<int> interconnect_values;
  for (int i = 0; i < path.size - 1; i++)
    interconnect_values.push_back(get_interconnect_value(path.path[i], path.path[i + 1]));
  return interconnect_values;
}

void find_all_paths(int rows, int cols, NodePath start, NodePath end, bool visited[3][3], NodePath path[], int path_length,
                    AllPaths* all_paths) {
  path[path_length++] = start;
  if (start.x == end.x && start.y == end.y) {
    store_path(all_paths, path, path_length);
    return;
  }
  visited[start.x][start.y] = true;
  for (int i = 0; i < 4; i++) {
    int nx = start.x + dx[i];
    int ny = start.y + dy[i];
    if (is_valid(nx, ny, rows, cols) && !visited[nx][ny])
      find_all_paths(rows, cols, (NodePath){nx, ny}, end, visited, path, path_length, all_paths);
  }
  visited[start.x][start.y] = false;
}

bool is_interconnect_blocked(std::vector<int>& blocked_interconnects, NodePath from, NodePath to) {
  int interconnect_value = get_interconnect_value(from, to);
  for (int val : blocked_interconnects) {
    if (val == interconnect_value)
      return true;
  }
  return false;
}

Path find_path_interconnect_blocked(int rows, int cols, NodePath start, NodePath end, std::vector<int>& blocked_interconnects) {
  Queue q;
  init_queue(&q);
  bool visited[rows][cols];
  memset(visited, false, sizeof(visited));
  enqueue(&q, start);
  visited[start.x][start.y] = true;
  Path paths[rows][cols];
  paths[start.x][start.y].size = 1;
  paths[start.x][start.y].path[0] = start;

  while (!is_empty(&q)) {
    NodePath current = dequeue(&q);
    if (current.x == end.x && current.y == end.y)
      return paths[current.x][current.y];

    for (int i = 0; i < 4; i++) {
      int nx = current.x + dx[i];
      int ny = current.y + dy[i];
      NodePath next = {nx, ny};

      if (is_valid(nx, ny, rows, cols) && !visited[nx][ny] && !is_interconnect_blocked(blocked_interconnects, current, next)) {
        enqueue(&q, next);
        visited[nx][ny] = true;
        paths[nx][ny] = paths[current.x][current.y];
        paths[nx][ny].path[paths[nx][ny].size++] = next;
      }
    }
  }
  Path empty_path;
  empty_path.size = 0;
  return empty_path;
}

SERIALIZE_BASE(NodePath, CEREAL_NVP(x), CEREAL_NVP(y))
SERIALIZE_BASE(Path, CEREAL_NVP(path), CEREAL_NVP(size))
CEREAL_REGISTER_DYNAMIC_INIT(pathfinder)