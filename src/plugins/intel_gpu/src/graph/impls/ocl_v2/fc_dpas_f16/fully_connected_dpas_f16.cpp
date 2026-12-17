// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_dpas_f16.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "common_utils/jitter.hpp"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "impls/ocl_v2/utils/kernel_generator.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "primitive_inst.h"
#include "registry/registry.hpp"

namespace cldnn {
namespace ocl {

namespace {

using ov::intel_gpu::ArgumentDescriptor;
using ov::intel_gpu::Arguments;
using ov::intel_gpu::DispatchDataFunc;
using ov::intel_gpu::ImplRuntimeParams;
using ov::intel_gpu::JitConstants;
using ov::intel_gpu::KernelData;
using ov::intel_gpu::RuntimeParams;
using ov::intel_gpu::ScalarDescriptor;
using ov::intel_gpu::ocl::KernelGenerator;
using ov::intel_gpu::ocl::PrimitiveImplOCL;
using ov::intel_gpu::ocl::Stage;

// Subgroup tile and workgroup arrangement, measured on an Arc Pro B70 at 1800 MHz for the accepted shapes.
// fc_dpas_f16.cl requires TM == 32 and N % TN == 0. 256 GRF: the 4 x 3 float8 accumulators of a 32 x 48 tile spill at 128.
constexpr int kTM = 32;
constexpr int kTN = 48;
constexpr int kWGM = 8;
constexpr int kWGN = 2;

struct FcShape {
    size_t M, N, K;
};

// N and K from the weights ([N, K] when transposed, [K, N] otherwise), M from the output.
FcShape fc_shape(const RuntimeParams& params) {
    const auto& w = params.get_input_layout(1).get_partial_shape();
    const bool nk = params.typed_desc<fully_connected>()->weights_transposed;
    const size_t N = static_cast<size_t>(w[nk ? 0 : 1].get_length());
    const size_t K = static_cast<size_t>(w[nk ? 1 : 0].get_length());
    return {ov::shape_size(params.output_layouts[0].get_shape()) / N, N, K};
}

// True when the weights are physically [K][N] (VNNI transform read), false for [N][K] (transposed read). The logical
// order is [N, K] for NK and [K, N] for KN; fbyx / ioyx store the first two dims swapped, e.g. a KN constant whose
// Transpose was folded into its format keeps the original [N][K] bytes.
bool weights_rows_are_k(const layout& w, bool nk) {
    const bool swapped = w.format == format::fbyx || w.format == format::ioyx;
    return nk == swapped;
}

// Dependency index of the residual operand of a fused eltwise sum, or -1 without one.
int residual_dep(const std::vector<fused_primitive_desc>& fused) {
    return fused.empty() ? -1 : fused[0].outer_dep_start_idx;
}

class FcDpasF16Generator : public KernelGenerator {
public:
    FcDpasF16Generator() : KernelGenerator("fc_dpas_f16") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        jit.make("TM", kTM);
        jit.make("TN", kTN);
        jit.make("WGM", kWGM);
        jit.make("WGN", kWGN);
        jit.make("W_KN", weights_rows_are_k(params.get_input_layout(1), params.typed_desc<fully_connected>()->weights_transposed) ? 1 : 0);
        jit.make("HAS_BIAS", params.typed_desc<fully_connected>()->bias.is_valid() ? 1 : 0);
        jit.make("HAS_RES", residual_dep(params.fused_desc) >= 0 ? 1 : 0);
        return jit;
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        return KernelGenerator::get_build_options(params) + " -cl-intel-256-GRF-per-thread";
    }

    // A, W, bias, residual, C, M, N, K. get_arguments() puts A in the bias / residual slots when they are absent.
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using T = ArgumentDescriptor::Types;
        return {{T::INPUT, 0}, {T::INPUT, 1}, {T::INPUT, 2}, {T::INPUT, 3}, {T::OUTPUT, 0}, {T::SCALAR, 0}, {T::SCALAR, 1}, {T::SCALAR, 2}};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            const auto s = fc_shape(params);
            const size_t wg_rows = static_cast<size_t>(kTM * kWGM);
            const size_t wg_cols = static_cast<size_t>(kTN * kWGN);
            auto& wgs = kd.params.workGroups;
            wgs.local = {16, static_cast<size_t>(kWGM * kWGN), 1};
            wgs.global = {16 * ((s.N + wg_cols - 1) / wg_cols), wgs.local[1] * ((s.M + wg_rows - 1) / wg_rows), 1};
            kd.params.scalars.clear();
            for (const size_t v : {s.M, s.N, s.K}) {
                ScalarDescriptor d;
                d.t = ScalarDescriptor::Types::INT32;
                d.v.s32 = static_cast<int32_t>(v);
                kd.params.scalars.push_back(d);
            }
        }};
    }
};

class FullyConnectedDpasF16Impl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::FullyConnectedDpasF16Impl)
    Stage::Ptr gemm = make_stage<FcDpasF16Generator>();

    FullyConnectedDpasF16Impl() : PrimitiveImplOCL(FullyConnectedDpasF16ImplementationManager::get_type_info_static()) {}
    FullyConnectedDpasF16Impl(const program_node& node, const RuntimeParams& params) : FullyConnectedDpasF16Impl() {
        add_stage(gemm, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<FullyConnectedDpasF16Impl>(this);
    }

    [[nodiscard]] kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        const auto& fc = static_cast<const fully_connected_inst&>(instance);
        const auto& params = *instance.get_impl_params();
        const auto in = instance.input_memory_ptr(0);
        const int res = residual_dep(params.fused_desc);
        kernel_arguments_data args;
        // Absent bias / residual slots are never read (HAS_BIAS / HAS_RES), but need a valid buffer.
        args.inputs = {in,
                       fc.weights_memory(),
                       params.typed_desc<fully_connected>()->bias.is_valid() ? fc.bias_memory() : in,
                       res >= 0 ? instance.dep_memory_ptr(static_cast<size_t>(res)) : in};
        args.outputs = {instance.output_memory_ptr(0)};
        return args;
    }
};

// The shape without its trailing 1s.
ov::Shape trim_ones(ov::Shape s) {
    while (s.size() > 1 && s.back() == 1) {
        s.pop_back();
    }
    return s;
}

// Dense f16 bfyx without padding: every tensor is read and written as a row-major 2D surface.
bool is_dense_f16(const layout& l) {
    return l.is_static() && l.data_type == data_types::f16 && l.format == format::bfyx && !l.data_padding;
}

// A forced impl type (unit tests) skips validate() and takes the first OCL manager of the registry, so FCs this impl
// rejects go to the generic OCL FC manager, the last OCL one with a matching shape type.
const ImplementationManager& generic_ocl_manager(shape_types shape_type) {
    const ImplementationManager* found = nullptr;
    for (const auto& m : ov::intel_gpu::Registry<fully_connected>::get_implementations()) {
        if (m->get_impl_type() == impl_types::ocl && (m->get_shape_type() & shape_type) == shape_type) {
            found = m.get();
        }
    }
    OPENVINO_ASSERT(found != nullptr && found->get_type_info() != FullyConnectedDpasF16ImplementationManager::get_type_info_static(),
                    "[GPU] fc_dpas_f16: no generic OCL FullyConnected implementation to fall back to");
    return *found;
}

#define FC_DPAS_REJECT(reason)                                                                              \
    do {                                                                                                    \
        GPU_DEBUG_TRACE_DETAIL << "[fc_dpas_f16] reject " << fc_node.id() << ": " << (reason) << std::endl; \
        return false;                                                                                       \
    } while (0)

// Every check except the fused ops: device, weights, dtypes / layouts and the routing window.
bool fc_core_ok(const program_node& node) {
    assert(node.is_type<fully_connected>());
    const auto& fc_node = node.as<fully_connected>();
    const auto& prim = fc_node.get_primitive();

    // A forced implementation (unit tests) names another kernel or the generic OCL path: keep it.
    if (node.get_program().get_config().get_force_implementations().count(fc_node.id()) != 0) {
        FC_DPAS_REJECT("implementation is forced");
    }
    // Xe2 only: the 2D block IO builtins need SG16, and the routing rule below was measured on Xe2 (B70) only.
    const auto& info = node.get_program().get_engine().get_device_info();
    if (info.arch != gpu_arch::xe2 || !info.supports_immad) {
        FC_DPAS_REJECT("not an Xe2 device with XMX");
    }
    // Plain f16 weights, [N, K] (NK, weights_transposed) or [K, N] (KN): ConvertMatMulToFullyConnected picks KN on XMX for
    // matmuls with at most 512 rows per batch, which includes rank-3 inputs such as [24, 325, K].
    using ov::intel_gpu::op::FcWeightsLayout;
    const bool nk = prim->weights_transposed && prim->weights_layout == FcWeightsLayout::NK;
    const bool kn = !prim->weights_transposed && prim->weights_layout == FcWeightsLayout::KN;
    if (prim->compressed_weights || prim->dynamic_quantized_activation || prim->hadamard_block != 0 || prim->weights_rank != 2 || (!nk && !kn)) {
        FC_DPAS_REJECT("not a plain NK / KN weights FC (compressed " + std::to_string(prim->compressed_weights) + ", dyn_quant " +
                       std::to_string(prim->dynamic_quantized_activation) + ", hadamard " + std::to_string(prim->hadamard_block) + ", weights_rank " +
                       std::to_string(prim->weights_rank) + ", transposed " + std::to_string(prim->weights_transposed) + ", layout " +
                       std::to_string(static_cast<int>(prim->weights_layout)) + ")");
    }

    const auto& in = fc_node.get_input_layout(0);
    const auto& out = fc_node.get_output_layout(0);
    const auto& wei = fc_node.weights().get_output_layout(false);
    if (!is_dense_f16(in) || !is_dense_f16(out) || wei.data_type != data_types::f16 || wei.data_padding || wei.is_dynamic() ||
        (wei.format != format::bfyx && wei.format != format::oiyx && wei.format != format::fbyx && wei.format != format::ioyx)) {
        FC_DPAS_REJECT("tensors are not dense static f16 bfyx (in " + in.to_short_string() + ", out " + out.to_short_string() + ", weights " +
                       wei.to_short_string() + ")");
    }
    // Weight layouts are canonicalized to 4D, so [N, K] arrives as [N, K, 1, 1].
    const auto& wps = wei.get_partial_shape();
    for (size_t i = 2; i < wps.size(); ++i) {
        if (wps[i].get_length() != 1) {
            FC_DPAS_REJECT("weights are not 2D");
        }
    }
    const auto N = static_cast<size_t>(wps[nk ? 0 : 1].get_length());
    const auto K = static_cast<size_t>(wps[nk ? 1 : 0].get_length());
    const size_t M = N == 0 ? 0 : ov::shape_size(out.get_shape()) / N;
    // The activation is [..., K] in its first input_size dims; the layout may carry trailing 1s (a rank-3 FC input is
    // [b, f, K, 1]).
    const auto& ips = in.get_partial_shape();
    if (prim->input_size == 0 || ips.size() < prim->input_size || ips[prim->input_size - 1].get_length() != static_cast<int64_t>(K) ||
        ov::shape_size(in.get_shape()) != M * K) {
        FC_DPAS_REJECT("activation is not [M, K] (" + ips.to_string() + ", input_size " + std::to_string(prim->input_size) + ")");
    }
    // K % 32: the k-loop step; it also makes every 2D row width / pitch a multiple of 16 B and >= 64 B.
    if (K % 32 != 0 || K == 0) {
        FC_DPAS_REJECT("K is not a multiple of 32");
    }
    // The measured win region against oneDNN (B70): N = 384 with M from 2048 to 7800. Outside it oneDNN was faster or
    // not measured.
    if (N % kTN != 0 || N > 384 || M < 2048 || M > 8192) {
        FC_DPAS_REJECT("shape outside the measured win region");
    }

    if (prim->bias.is_valid()) {
        const auto& b = fc_node.bias().get_output_layout(false);
        if (b.data_type != data_types::f16 || b.data_padding || b.is_dynamic() || ov::shape_size(b.get_shape()) != N) {
            FC_DPAS_REJECT("bias is not f16 [N]");
        }
    }
    return true;
}

}  // namespace

bool FullyConnectedDpasF16ImplementationManager::validate_impl(const program_node& node) const {
    if (!fc_core_ok(node)) {
        return false;
    }
    const auto& fc_node = node.as<fully_connected>();
    const auto& prim = fc_node.get_primitive();
    const auto& out = fc_node.get_output_layout(0);

    // Fused ops: none, or one eltwise sum with a dense f16 tensor of the output shape (a residual add).
    const auto& fused = fc_node.get_fused_primitives();
    if (fused.size() > 1) {
        FC_DPAS_REJECT("more than one fused op");
    }
    if (fused.size() == 1) {
        const auto& f = fused[0];
        if (!f.is_type<eltwise>()) {
            FC_DPAS_REJECT("fused op is not an eltwise");
        }
        const auto elt = f.typed_desc<eltwise>();
        const bool unit_coeffs = std::all_of(elt->coefficients.begin(), elt->coefficients.end(), [](float c) {
            return c == 1.0F;
        });
        if (elt->mode != eltwise_mode::sum || !unit_coeffs || !elt->stride.empty() || f.deps.size() != 1 || !f.has_outer_dep() ||
            f.get_output_layout().data_type != data_types::f16) {
            FC_DPAS_REJECT("fused eltwise is not a plain f16 sum");
        }
        const auto dep = static_cast<size_t>(f.outer_dep_start_idx);
        if (dep >= fc_node.get_dependencies().size()) {
            FC_DPAS_REJECT("fused eltwise operand not found");
        }
        // Same element count and leading dims as the output (trailing 1s aside): one dense [M, N] surface.
        const auto& r = fc_node.get_dependency(dep).get_output_layout(false);
        if (!is_dense_f16(r) || trim_ones(r.get_shape()) != trim_ones(out.get_shape())) {
            FC_DPAS_REJECT("fused eltwise operand is not a dense f16 tensor of the output shape");
        }
    }

    GPU_DEBUG_TRACE_DETAIL << "[fc_dpas_f16] accept " << fc_node.id() << (prim->weights_transposed ? " NK" : " KN") << " "
                           << fc_node.weights().get_output_layout(false).format.to_string() << (prim->bias.is_valid() ? " bias" : "")
                           << (fused.empty() ? "" : " residual") << std::endl;
    return true;
}

// The fusion pass lets an FC take post-ops only when its preferred impl applies them; this impl applies one residual sum
// (validate_impl hands any other fused op back to oneDNN, which applies it as a post-op).
bool FullyConnectedDpasF16ImplementationManager::accepts_post_op_fusion(const program_node& node) {
    return node.is_type<fully_connected>() && node.get_fused_primitives().empty() && fc_core_ok(node);
}

std::unique_ptr<primitive_impl> FullyConnectedDpasF16ImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<fully_connected>());
    if (!validate_impl(node)) {
        return generic_ocl_manager(get_shape_type(node)).create_impl(node, params);
    }
    return std::make_unique<FullyConnectedDpasF16Impl>(node, params);
}

// Without a node (runtime impl updates) the fused ops cannot be validated: use the generic OCL impl.
std::unique_ptr<primitive_impl> FullyConnectedDpasF16ImplementationManager::create_impl(const kernel_impl_params& params) const {
    return generic_ocl_manager(get_shape_type(params)).create_impl(params);
}

in_out_fmts_t FullyConnectedDpasF16ImplementationManager::query_formats(const program_node& node) const {
    if (!validate_impl(node)) {
        return generic_ocl_manager(get_shape_type(node)).query_formats(node);
    }
    return {};
}

}  // namespace ocl
}  // namespace cldnn

#undef FC_DPAS_REJECT

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::FullyConnectedDpasF16Impl)
