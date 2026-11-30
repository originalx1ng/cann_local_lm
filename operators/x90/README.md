# KirinX90 算子开发

工作分支：`feat/x90-operators`；上游基线：`f57cfb2`。当前 Add 已在 X90 的 `HIAI_F` 加速器完成 `[8,2048]` FP16 验收，16384 个元素全部一致。四个后续算子按 Swish、SoftplusV2、L2Normalize、逐通道 Conv1D 分目录开发，GDN 独立维护。

## 目录与职责

```text
operators/x90/                         # 算子源码、精度标杆、接口契约
├── add/                               # 已通过真机验收的 Ascend C 起点
│   ├── op_host/                       # 注册、shape/dtype 推导、tiling
│   ├── op_kernel/                     # Ascend C kernel
│   ├── prepare.py                     # 从安装的 CANN 模板生成工程
│   └── x90_add.json                    # 算子声明
├── swish/                             # README.md + reference.py
├── softplus/                          # README.md + reference.py
├── l2_normalize/                      # README.md + reference.py
├── depthwise_conv1d/                  # README.md + reference.py
└── gated_delta_rule/                  # README.md + reference.py

examples/x90_operators/                # 端到端编译、部署、精度验证
├── add/                               # GE 图、OHOS runner、数据及构建脚本
├── reports/                           # 可入库的验收摘要，按日期命名
└── artifacts/<op>/                    # 不入库的生成产物
    ├── package/                       # 本次运行所需模型、执行器、输入及标杆
    ├── bundles/                       # 部署压缩包
    ├── build-<run-id>/                # 编译目录或编译日志
    └── runs/<run-id>/                 # 真机输出、日志、截图、精度结果

tests/python/operators/x90/           # 每个算子一个 test_<op>.py
```

## 开发顺序与状态

| 算子 | 入口 | 当前状态 |
| --- | --- | --- |
| Add | [源码契约](add/README.md)、[构建与真机运行](../../examples/x90_operators/add/README.md) | FP16 真机通过；其他形状和性能未验收 |
| Swish | [swish/](swish/README.md) | CPU 标杆通过；待验证 GE 分解 |
| SoftplusV2 | [softplus/](softplus/README.md) | CPU 标杆通过；待验证稳定分解和属性语义 |
| L2Normalize | [l2_normalize/](l2_normalize/README.md) | CPU 标杆通过；待验证 FP32 归约 |
| Conv2DV2 的逐通道 Conv1D 场景 | [depthwise_conv1d/](depthwise_conv1d/README.md) | CPU 标杆通过；待接入切片乘加或专用 kernel |
| GDN decode → prefill | [gated_delta_rule/](gated_delta_rule/README.md) | CPU 标杆通过；kernel/tiling 未实现 |

四个简单算子先验证基础算子分解；确需 Ascend C 时，在对应目录增加 `op_host/`、`op_kernel/` 和声明文件。当前未创建占位 kernel，也未切换生产 converter。`ChunkGatedDeltaRule` 的 GE 声明已增加 FP16 并保留 BF16，这只修正类型声明。

## 目录约定

1. 算子目录使用表中的 snake_case 名称。`reference.py` 只放 CPU 精度标杆，`README.md` 记录 shape、dtype、属性、状态布局及支持边界。
2. 每增加一个端到端用例，在 `examples/x90_operators/<op>/` 放 GE 图、数据生成/校验和运行脚本。可复用逻辑出现后再提取共享代码。
3. 单算子测试放 `tests/python/operators/x90/test_<op>.py`。生产 converter 分解仍接入原有 `cann_local_lm/converter/`，其集成测试放 `tests/python/converter/`。
4. 生成物统一写到 `examples/x90_operators/artifacts/<op>/`。复验使用新的 run-id；保留历史验收输出，不把 OMC、ELF、压缩包、日志或截图混入源码目录。
5. 验收摘要放 `examples/x90_operators/reports/<date>[-<op>].json`，包含执行环境、输入形状/种子、产物 SHA256、误差和本地原始证据路径。编译成功、CPU 精度通过、真机通过分别记录。

## 验证入口

在仓库根目录运行（依赖 PyTorch、NumPy，不依赖 torchair）：

```bash
python -m unittest discover -s tests/python/operators/x90 -p 'test_*.py' -v
# 单个算子，例如 Softplus：
python -m unittest discover -s tests/python/operators/x90 -p test_softplus.py -v
```

[Add 验收及 CPU 标杆记录](../../examples/x90_operators/reports/2026-11-30.json) 保留了整理前的实测结果。目录整理将原来合并的 Softplus/Conv1D 非法参数测试拆到各自文件，总计 10 项测试，覆盖内容不变。GDN 与完整模型仍未真机验收。

## 官方资料

- [Ascend C 支持范围](https://developer.huawei.com/consumer/cn/doc/hiai-guides/cannkit-introduction-to-ascend-c-0000002122163424/)
- [创建算子工程](https://developer.huawei.com/consumer/cn/doc/hiai-guides/cannkit-creating-an-operator-project-0000002157601621/)
- [算子工程编译](https://developer.huawei.com/consumer/cn/doc/hiai-guides/cannkit-operator-project-compilation-0000002122321636/)
- [图编译和执行](https://developer.huawei.com/consumer/cn/doc/hiai-guides/cannkit-graph-compilation-and-execution-0000002157601637/)

支持范围以当前 CANN 9.3.0 与目标设备实测为准。Add 通过不代表其他算子或完整模型已通过。
