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

#include <cstddef>
#include <cstdint>

#include "task_args.h"
#include "utils/retained_temp_bump.h"

inline bool
is_readonly_host_input(const ChipTensor &tensor, const ArgDirection *signature, size_t signature_count, size_t index) {
    return signature != nullptr && index < signature_count && signature[index] == ArgDirection::IN &&
           tensor.address_space == AddressSpace::HOST && tensor.transfer == TensorTransfer::H2D && tensor.nbytes() != 0;
}

// A single tensor needs one contiguous RTS allocation. Its argument packet
// also reserves one alignment unit and has a 32-bit length.
inline bool fits_launch_input_packet(uint64_t bytes) { return bytes <= UINT32_MAX - RetainedTempBump::kAlignment; }

inline bool
is_launch_input_tensor(const ChipTensor &tensor, const ArgDirection *signature, size_t signature_count, size_t index) {
    return is_readonly_host_input(tensor, signature, signature_count, index) &&
           fits_launch_input_packet(tensor.nbytes());
}

inline size_t packed_tensor_staging_bytes(const ChipTensor &tensor) {
    if (tensor.transfer != TensorTransfer::H2D) return 0;
    return RetainedTempBump::align_up(static_cast<size_t>(tensor.nbytes()));
}

/**
 * How many bytes of retained temporary buffer one run's device arguments need.
 *
 * This is one half of a pair that must not drift: a bind sizes the buffer with
 * this function and then slices it in its own argument loop, so the two have to
 * agree on which tensors take a slice and how much each consumes. A tensor
 * counted here but not sliced there — or the reverse — shifts every later slice
 * off the offsets this size was computed from, and nothing detects it until a
 * kernel reads the wrong bytes. It lives here, in one copy shared by both
 * runtimes and both architectures, precisely because that failure is silent.
 *
 * Precondition: validate_program_tensor_transfers returned 0 for this call. Thus HOST
 * transfers are contiguous H2D with zero start_offset. HOST/NONE and DEVICE/NONE
 * have no device staging slice in this sizing pass or the bind allocation loop.
 *
 * The predicate: only a nonempty HOST/H2D tensor takes
 * one, rounded up to the bump's slice alignment — including a pure `OUT`
 * tensor, which needs the device buffer but no H2D copy-in, so this is not the
 * same set as the tensors `bind.args` reports as `h2d=`.
 *
 * Separate from `utils/retained_temp_bump.h` so that header stays free of
 * task_interface types; it needs only <cstddef>, and its unit test compiles
 * without the task_interface include path this header requires.
 */
inline size_t packed_temp_bytes(const ChipStorageTaskArgs *orch_args) {
    size_t required = 0;
    for (int i = 0; i < orch_args->tensor_count(); i++) {
        required += packed_tensor_staging_bytes(orch_args->tensor(i));
    }
    return required;
}
