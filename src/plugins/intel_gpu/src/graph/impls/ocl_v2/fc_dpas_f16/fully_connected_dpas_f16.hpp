// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "fully_connected_inst.h"
#include "registry/implementation_manager.hpp"

namespace cldnn {
namespace ocl {

// f16 FullyConnected with Xe2 DPAS and 2D block IO (fc_dpas_f16.cl): C = A * W^T [+ bias] [+ residual].
// It is placed before oneDNN in the registry and accepts only the shapes where it measured faster than the oneDNN
// matmul on an Arc Pro B70 (N % 48 == 0, N <= 384, 2048 <= M <= 8192); everything else keeps oneDNN.
struct FullyConnectedDpasF16ImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::fc::dpas_f16")
    explicit FullyConnectedDpasF16ImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr)
        : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    std::unique_ptr<primitive_impl> create_impl(const kernel_impl_params& params) const override;
    in_out_fmts_t query_formats(const program_node& node) const override;
    bool validate_impl(const program_node& node) const override;
    // True when the FC passes every check except the fused ops and has none yet: it may take one fused residual sum.
    static bool accepts_post_op_fusion(const program_node& node);
};

}  // namespace ocl
}  // namespace cldnn
