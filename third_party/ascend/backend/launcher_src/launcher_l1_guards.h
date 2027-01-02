// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_ASCEND_LAUNCHER_L1_GUARDS_H
#define TRITON_ASCEND_LAUNCHER_L1_GUARDS_H

#include <algorithm>
#include <cstdint>
#include <initializer_list>

namespace triton::ascend::l1guard {

inline int64_t ceilDiv(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

inline bool pairedGrid1D(int x, int y, int z, int64_t capacity,
                         int64_t residentStride = INT32_MAX) {
  return x > 0 && x % 2 == 0 && y == 1 && z == 1 &&
         std::min<int64_t>(x / 2, residentStride) <= capacity;
}

inline bool fixedGrid(int x, int y, int z, int64_t programs,
                      int64_t capacity) {
  return x == programs && pairedGrid1D(x, y, z, capacity);
}

inline bool programGrid(int x, int y, int z,
                        std::initializer_list<int64_t> inputStrides,
                        int64_t residentStride, int64_t capacity, bool loop) {
  if (x <= 0 || y <= 0 || z <= 0)
    return false;
  // The ordinary vector stride for a ProgramLoop is twice the resident
  // stride. Leave room for the lookahead in the kernel's signed i32 domain.
  const int64_t limit = INT32_MAX - 2 * residentStride + (loop ? 1 : 0);
  if (x > limit / y)
    return false;
  const int64_t xy = int64_t{x} * y;
  if (xy > limit / z)
    return false;
  const int64_t programs = xy * z;
  if (loop && programs % 2)
    return false;
  // The programmed stride is distinct from the allocation and transfer widths.
  for (int64_t stride : inputStrides)
    if (stride <= 0 || stride > INT32_MAX)
      return false;
  return std::min(ceilDiv(programs, 2), residentStride) <= capacity;
}

inline bool persistentTiles(int x, int y, int z, int64_t programs,
                            int64_t steps, int64_t rowTasks, int64_t stride,
                            int64_t compiledStride, int64_t tileRows,
                            int64_t tileCols, int64_t bytes, int64_t capacity) {
  if (!fixedGrid(x, y, z, programs, capacity) || steps <= 0 ||
      steps > INT32_MAX || rowTasks <= 0 || rowTasks > INT32_MAX ||
      stride != compiledStride)
    return false;
  // Bound q + N * floor(i/C) before multiplying in the device index domain.
  const int64_t columns = compiledStride / tileCols;
  const int64_t round = (steps - 1) / columns;
  if (round > (INT32_MAX - (programs - 1)) / programs)
    return false;
  const int64_t last =
      std::min(rowTasks - 1, programs - 1 + programs * round);
  if (last > INT32_MAX / tileRows)
    return false;
  const int64_t column =
      std::min(steps - 1 - (last / programs) * columns, columns - 1);
  const int64_t tail = column * tileCols + tileCols - 1;
  const int64_t lastRow = last * tileRows + tileRows - 1;
  return lastRow <= (INT64_MAX / bytes - tail) / stride;
}

inline bool tiles2D(int x, int y, int z, int64_t rows, int64_t cols,
                    int64_t stride, int64_t tileRows, int64_t tileCols,
                    int64_t bytes, int64_t capacity, bool partial) {
  if (!pairedGrid1D(x, y, z, capacity) || rows <= 0 ||
      rows > INT32_MAX - (tileRows - 1) || cols <= 0 ||
      cols > INT32_MAX - tileCols || stride <= 0 || stride > INT32_MAX ||
      cols > stride || (!partial && (rows % tileRows || cols % tileCols)))
    return false;
  const int64_t tasks = ceilDiv(rows, tileRows);
  if (tasks + x - 1 > INT32_MAX / tileRows)
    return false;
  const int64_t steps = ceilDiv(tasks, x) * ceilDiv(cols, tileCols);
  // Bound the last row/byte offset before signed multiplication.
  if (rows - 1 > (INT64_MAX / bytes - cols) / stride)
    return false;
  return steps > 0 && steps < INT32_MAX;
}

inline bool jaggedTiles(int x, int y, int z, int64_t inputStride,
                        int64_t stride, int64_t matrixStride,
                        int64_t tileRows, int64_t tileCols,
                        int64_t residentStride, int64_t capacity) {
  // Resident trios loop over logical sequence pairs. The dense output extent
  // also bounds flattened stream steps and their next-step lookahead.
  if (!pairedGrid1D(x, y, z, capacity, residentStride) || stride <= 0 ||
      stride > INT32_MAX - tileCols || inputStride != stride ||
      matrixStride <= 0 || matrixStride % stride || matrixStride > INT32_MAX / x)
    return false;
  const int64_t rows = matrixStride / stride;
  if (rows > INT32_MAX - (tileRows - 1))
    return false;
  const int64_t steps = ceilDiv(rows, tileRows) * ceilDiv(stride, tileCols);
  return steps > 0 && steps < INT32_MAX;
}

inline bool flatTiles(int x, int y, int z, int64_t size, int64_t width,
                      int64_t residentStride, int64_t capacity) {
  if (x <= 0 || x > INT32_MAX - 2 * residentStride || y != 1 || z != 1 ||
      size < 0 || size > INT32_MAX || int64_t{x - 1} * width > INT32_MAX)
    return false;
  return std::min(ceilDiv(x, 2), residentStride) <= capacity;
}

} // namespace triton::ascend::l1guard
#endif
