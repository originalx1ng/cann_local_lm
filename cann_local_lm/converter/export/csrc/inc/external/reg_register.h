// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// =============================================================================
// reg_register.h — CANN-LM 自研算子注册
//
// CANN 库 (libge_compiler.so + opp 算子包) 已内置全部标准算子 (MatMul/Add/
// FusedInferAttentionScore/AddRmsNorm/RotaryMul 等 80+), 无需在此重复注册。
// 本文件注册 ChunkGatedDeltaRule 和四个 X90 自定义算子。
//
// 验证方式: 注释掉本文件后编译, GE 报 "not registered" 的算子即为需保留项。
// 参见 csrc/tools/README.md: "自研算子注册"；标准算子由 CANN opp 运行时加载
// =============================================================================

#include <graph/operator_reg.h>

namespace ge {

// ChunkGatedDeltaRule: qwen3.5 线性注意力融合算子
// (cann_local_lm::chunk_gated_delta_rule -> ge.ChunkGatedDeltaRule)
// CANN 库无此算子, 必须在此注册才能编译 qwen3.5 模型。
// FP16 covers the KirinX90 export ABI. This declaration does not supply an
// X90 kernel; the matching OPP implementation must be installed separately.
REG_OP(ChunkGatedDeltaRule)
    .INPUT(query, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(key, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(value, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(beta, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(initial_state, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(actual_seq_lengths, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(g, TensorType({DT_FLOAT}))
    .OUTPUT(out, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(final_state, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(scale_value, Float, 1.0f)
    .OP_END_FACTORY_REG(ChunkGatedDeltaRule)

// KirinX90 simple operator source package: cann_local_lm_x90_simple.
REG_OP(X90Swish)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(X90Swish)

REG_OP(X90Softplus)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(beta, Float, 1.0f)
    .ATTR(threshold, Float, 20.0f)
    .OP_END_FACTORY_REG(X90Softplus)

REG_OP(X90L2Normalize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(axis, Int, -1)
    .ATTR(eps, Float, 1e-6f)
    .OP_END_FACTORY_REG(X90L2Normalize)

REG_OP(X90DepthwiseConv1D)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(weight, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(padding, Int, 0)
    .OP_END_FACTORY_REG(X90DepthwiseConv1D)

} // namespace ge
