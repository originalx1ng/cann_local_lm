# 完整模型：构建、运行和性能分析

Gemma 与 Qwen 是并列的模型目录。代码和操作脚本入库；原始模型、编译产物、运行包和 trace 都放在各模型的 `output/`，由 Git 忽略。

```text
examples/x90_models/
├── run_profile.ps1          # 两模型共用的启动入口
├── gemma4/                  # Gemma 转换、部署、问答及专用分析
│   └── output/
│       ├── hf/              # 原始模型
│       ├── compiled/        # 导出图、编译图及权重
│       ├── runtime/         # 设备配置、embedding 和历史程序
│       ├── trace/<任务>/    # 原始数据、日志、图表
│       └── archive/         # 历史构建文件及旧采集器快照
├── qwen3_5/                 # Qwen 转换、部署、校验及专用分析
│   ├── reports/             # 小体积验证记录，入库
│   └── output/
│       ├── hf/
│       ├── exported/
│       ├── runtime-native-v6-20261201/
│       ├── trace/<任务>/
│       └── archive/
├── profiling/               # 公共构建、采集、内存导出、分析入口
├── tools/                   # 公共依赖说明与签名工具构建脚本
│   └── local/               # SDK、JAR、安装包等，不入库
└── vm/                      # 可选编译虚拟机创建、配置、连接脚本
    └── local/               # 磁盘、镜像、密钥和缓存，不入库
```

原有 Qwen `output/20261130/`、`20261201/` 继续保存运行包和验证附件。`archive/` 是迁移前的历史资料，旧脚本里的旧路径仅供追溯；日常使用统一入口。

1. 按 [公共依赖说明](tools/README.md) 准备 Python、Native SDK、Java、HDC 和签名工具。
2. 按 [Gemma](gemma4/README.md) 或 [Qwen](qwen3_5/QUICKSTART.md) 准备并部署完整模型。已有 Linux 编译环境可直接使用；需要 VMware 时再看 [vm/](vm/README.md)。
3. 在仓库根目录执行：

```powershell
.\examples\x90_models\run_profile.ps1 -Model gemma -EnableDebug
.\examples\x90_models\run_profile.ps1 -Model qwen3.5 -EnableDebug
```

共同参数、计时口径和分析命令见 [profiling/](profiling/README.md)。不加 `-EnableDebug` 时关闭新增诊断宏。引擎编译时间、TTFT、请求端到端时间均明确打印。

正式性能报告仍在根目录 [reports/](../../reports/)。算子实现和单算子验证保留在 [operators/x90/](../../operators/x90/README.md) 与其下的 [test/](../../operators/x90/test/README.md)。外层两个模型目录已拆分迁入，详情见 [迁移记录](../../docs/update_summary/2026-12-09-model-directory-layout.md)。
