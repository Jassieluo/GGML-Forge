#pragma once

// Umbrella header for the Forge Ops public API. Prefer the focused headers when
// only part of the surface is needed:
//   ops/builders.h   ggml_ops_* graph builders
//   ops/kernel.h     kernel registration, probing, dispatch, hook lifecycle
//   ops/virtual_ops.h virtual op ids, ops_is_virt_op, ops_new_virtual_node
//   ops/validation.h contract validation routing used by backend probes
//   ops/params.h     node parameter structs and ops_extract_* accessors

#include "ops/types.h"
#include "ops/virtual_ops.h"
#include "ops/kernel.h"
#include "ops/validation.h"
#include "ops/params.h"
#include "ops/builders.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
