// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>

#include "primitive_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// fc_dpas_f16 (ocl::fc::dpas_f16): f16 FullyConnected with Xe2 DPAS, routed ahead of oneDNN for N % 48 == 0, N <= 384,
// 2048 <= M <= 8192, K % 32 == 0, with an optional bias and an optional fused residual sum.
namespace {

constexpr const char* kDpasImpl = "ocl::fc::dpas_f16";

struct dpas_fc_params {
    std::vector<int64_t> in_shape;  // [..., K] (+ trailing 1s past input_size); M = product of the dims before K
    int64_t n;
    bool bias;
    bool residual;
    bool kn;            // weights [K, N] (weights_transposed = false), the layout rank-3 FCs get on XMX
    bool expect_dpas;   // inside the routing window
    bool fbyx = false;  // KN weights stored in fbyx, i.e. the [N][K] bytes (a KN constant whose Transpose was folded)
};

std::ostream& operator<<(std::ostream& os, const dpas_fc_params& p) {
    for (size_t i = 0; i < p.in_shape.size(); ++i)
        os << (i ? "x" : "in") << p.in_shape[i];
    return os << "_n" << p.n << (p.bias ? "_bias" : "") << (p.residual ? "_res" : "") << (p.kn ? "_kn" : "_nk") << (p.fbyx ? "_fbyx" : "")
              << (p.expect_dpas ? "" : "_outside");
}

bool dpas_fc_supported(engine& engine) {
    const auto& info = engine.get_device_info();
    return info.arch == gpu_arch::xe2 && info.supports_immad;
}

class fully_connected_gpu_dpas_f16 : public ::testing::TestWithParam<dpas_fc_params> {
public:
    static std::string GetTestCaseName(const testing::TestParamInfo<dpas_fc_params>& obj) {
        std::ostringstream ss;
        ss << obj.param;
        return ss.str();
    }

    static void run(const dpas_fc_params& p, bool is_caching_test = false) {
        auto& engine = get_test_engine();
        if (!dpas_fc_supported(engine))
            GTEST_SKIP() << "fc_dpas_f16 needs an Xe2 device with XMX";

        const size_t rank = p.in_shape.size();
        const int64_t k = p.in_shape[rank - 1];
        int64_t m = 1;
        for (size_t i = 0; i + 1 < rank; ++i)
            m *= p.in_shape[i];
        std::vector<int64_t> out_shape = p.in_shape;
        out_shape[rank - 1] = p.n;

        // Resolution 1/1000 (not a power of two): coarse or periodic data can hide row / column misreads.
        tests::random_generator rg(GET_SUITE_NAME);
        auto x = rg.generate_random_1d<ov::float16>(m * k, -1.0f, 1.0f, 1000);
        auto w = rg.generate_random_1d<ov::float16>(p.n * k, -0.05f, 0.05f, 1000);
        auto b = rg.generate_random_1d<ov::float16>(p.n, -1.0f, 1.0f, 1000);
        auto r = rg.generate_random_1d<ov::float16>(m * p.n, -1.0f, 1.0f, 1000);

        auto input_mem = engine.allocate_memory({ov::PartialShape(p.in_shape), data_types::f16, format::bfyx});
        // w is [N, K]; the KN case stores its transpose
        auto weights_mem =
            engine.allocate_memory({p.kn ? ov::PartialShape{k, p.n} : ov::PartialShape{p.n, k}, data_types::f16, p.fbyx ? format::fbyx : format::bfyx});
        set_values(input_mem, x);
        if (p.kn && !p.fbyx) {
            std::vector<ov::float16> wt(w.size());
            for (int64_t n = 0; n < p.n; ++n)
                for (int64_t kk = 0; kk < k; ++kk)
                    wt[kk * p.n + n] = w[n * k + kk];
            set_values(weights_mem, wt);
        } else {
            set_values(weights_mem, w);
        }

        topology topology(input_layout("input", input_mem->get_layout()), data("weights", weights_mem));
        if (p.bias) {
            auto bias_mem = engine.allocate_memory({{1, p.n}, data_types::f16, format::bfyx});
            set_values(bias_mem, b);
            topology.add(data("bias", bias_mem));
        }
        topology.add(fully_connected("fc_prim", input_info("input"), "weights", p.bias ? "bias" : "", rank, 2, !p.kn));
        std::string out_id = "fc_prim";
        memory::ptr res_mem;
        if (p.residual) {
            res_mem = engine.allocate_memory({ov::PartialShape(out_shape), data_types::f16, format::bfyx});
            set_values(res_mem, r);
            topology.add(input_layout("residual", res_mem->get_layout()));
            topology.add(eltwise("sum", {input_info("fc_prim"), input_info("residual")}, eltwise_mode::sum, data_types::f16));
            out_id = "sum";
        }
        // An eltwise that is a network output is never fused, so give it a consumer.
        topology.add(reorder("out", input_info(out_id), format::bfyx, data_types::f32));

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::optimize_data(true));
        network::ptr net = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        net->set_input_data("input", input_mem);
        if (p.residual) {
            net->set_input_data("residual", res_mem);
        }
        auto outputs = net->execute();

        // The impl reports its type name with a trailing suffix, so match the prefix.
        auto is_dpas = [&](const primitive_id& id) {
            const auto inst = net->get_primitive(id);
            return inst->get_impl() != nullptr && inst->get_impl()->get_kernel_name().rfind(kDpasImpl, 0) == 0;
        };
        if (p.expect_dpas) {
            ASSERT_TRUE(is_dpas("fc_prim")) << net->get_primitive("fc_prim")->get_impl()->get_kernel_name();
            if (p.residual) {
                ASSERT_TRUE(net->get_primitive("fc_prim")->get_node().has_fused_primitives());
            }
        } else {
            // Another impl may fuse or rename the FC node, so check every executed primitive.
            for (const auto& id : net->get_executed_primitive_ids()) {
                ASSERT_FALSE(is_dpas(id)) << id;
            }
        }

        std::vector<double> ref(m * p.n);
        double max_abs = 0.0;
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t n = 0; n < p.n; ++n) {
                double acc = 0.0;
                for (int64_t kk = 0; kk < k; ++kk)
                    acc += static_cast<double>(x[row * k + kk]) * static_cast<double>(w[n * k + kk]);
                if (p.bias)
                    acc += static_cast<double>(b[n]);
                if (p.residual)
                    acc += static_cast<double>(r[row * p.n + n]);
                ref[row * p.n + n] = acc;
                max_abs = std::max(max_abs, std::fabs(acc));
            }
        }

        auto out_mem = outputs.at("out").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> out(out_mem, get_test_stream());
        ASSERT_EQ(out_mem->get_layout().count(), ref.size());
        // f32 accumulation rounded once to f16: a few f16 ULPs of the largest output.
        const double tol = 4e-3 * std::max(max_abs, 1.0);
        size_t bad = 0, first_bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const bool ok = std::isfinite(out[i]) && std::fabs(out[i] - ref[i]) <= tol;
            if (!ok && bad++ == 0)
                first_bad = i;
        }
        ASSERT_EQ(bad, 0u) << "first mismatch at row " << first_bad / p.n << " col " << first_bad % p.n << ": " << out[first_bad] << " vs " << ref[first_bad]
                           << " (tol " << tol << ")";
    }
};

TEST_P(fully_connected_gpu_dpas_f16, basic) {
    run(GetParam());
}

TEST_P(fully_connected_gpu_dpas_f16, cached) {
    run(GetParam(), true);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         fully_connected_gpu_dpas_f16,
                         ::testing::Values(
                             // rf-detr DINOv2-S encoder: fc2 and attention output projection (rank-3 input and KN weights as in the model)
                             dpas_fc_params{{24, 325, 1536}, 384, true, true, true, true},
                             dpas_fc_params{{24, 325, 384}, 384, true, true, true, true},
                             dpas_fc_params{{24, 325, 1536}, 384, true, true, false, true},
                             // KN weights in fbyx (the [N][K] bytes), as the rf-detr encoder FCs reach the impl
                             dpas_fc_params{{24, 325, 1536}, 384, true, true, true, true, true},
                             dpas_fc_params{{24, 325, 384}, 384, true, true, true, true, true},
                             dpas_fc_params{{2050, 64}, 48, true, false, true, true, true},
                             // 2D input, no bias / no residual, each alone, both weight layouts
                             dpas_fc_params{{2048, 384}, 384, false, false, false, true},
                             dpas_fc_params{{2048, 384}, 384, false, false, true, true},
                             dpas_fc_params{{2048, 384}, 384, true, false, true, true},
                             dpas_fc_params{{2048, 384}, 384, false, true, false, true},
                             // M tail (not a multiple of the 32-row tile or the 256-row workgroup), the smallest N and K,
                             // an N that is not a multiple of the 96-column workgroup
                             dpas_fc_params{{2050, 64}, 48, true, true, true, true},
                             dpas_fc_params{{2050, 64}, 48, true, true, false, true},
                             dpas_fc_params{{8191, 32}, 336, true, true, true, true},
                             dpas_fc_params{{8191, 32}, 336, true, true, false, true},
                             // outside the routing window: other impls must keep these
                             dpas_fc_params{{2048, 384}, 1536, true, false, true, false},
                             dpas_fc_params{{1024, 384}, 384, true, true, true, false},
                             dpas_fc_params{{8200, 384}, 384, true, true, true, false},
                             dpas_fc_params{{2048, 384}, 400, true, false, false, false},
                             dpas_fc_params{{2048, 48}, 384, true, false, true, false}),
                         fully_connected_gpu_dpas_f16::GetTestCaseName);

}  // namespace
