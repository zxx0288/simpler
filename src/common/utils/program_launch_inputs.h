/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "common/host_api.h"
#include "utils/temp_buffer_plan.h"
#include "worker/runtime_c_api.h"

// Each packet owner keeps its inputs at stable addresses. Bind them as ordinary
// DEVICE arguments so typed views, predicates and opaque scalars all keep the
// address the orchestration observed.
inline int bind_program_launch_inputs(
    const HostApi &api, const ChipStorageTaskArgs &args, const ArgDirection *signature, size_t directions,
    ChipStorageTaskArgs &bound, std::vector<std::shared_ptr<const void>> &owners, uint64_t *rts_bytes = nullptr
) {
    bound = args;
    if (rts_bytes) *rts_bytes = 0;
    if (!api.launch_owns_execution_image()) return 0;
    std::array<HostLaunchInput, CHIP_MAX_TENSOR_ARGS> inputs;
    std::array<int, CHIP_MAX_TENSOR_ARGS> indices;
    size_t count = 0;
    for (int i = 0; i < bound.tensor_count(); ++i) {
        const auto &tensor = bound.tensor(i);
        if (!is_readonly_host_input(tensor, signature, directions, i)) continue;
        if (!tensor.buffer.addr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        const auto bytes = tensor.nbytes();
        if (!fits_launch_input_packet(bytes)) continue;
        inputs[count] = {reinterpret_cast<const void *>(tensor.buffer.addr), static_cast<size_t>(bytes)};
        indices[count++] = i;
    }
    if (!count) return 0;
    std::vector<std::shared_ptr<const void>> acquired;
    const int rc = api.deliver_launch_inputs(inputs.data(), count, &acquired);
    if (rc != 0) return rc;
    if (acquired.empty()) return PTO_RUNTIME_ERR_INTERNAL;
    for (const auto &owner : acquired) {
        if (!owner) return PTO_RUNTIME_ERR_INTERNAL;
    }
    uint64_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto address = reinterpret_cast<uintptr_t>(inputs[i].device);
        const auto bytes = inputs[i].bytes;
        if (!address || address % RetainedTempBump::kAlignment != 0 || bytes > UINTPTR_MAX - address)
            return PTO_RUNTIME_ERR_INTERNAL;
        auto &tensor = bound.tensor(indices[i]);
        tensor.buffer = {address, bytes};
        tensor.address_space = AddressSpace::DEVICE;
        tensor.transfer = TensorTransfer::NONE;
        total += bytes;
    }
    owners = std::move(acquired);
    if (rts_bytes) *rts_bytes = total;
    return 0;
}
