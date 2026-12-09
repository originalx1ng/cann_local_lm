# 自定义算子

按目标平台组织源码与精度标杆，当前入口为 [KirinX90 算子开发](x90/README.md)。

- 算子实现与接口契约：`operators/<platform>/<op>/`
- 编译、运行及验收用例：`operators/<platform>/test/<op>/`
- CPU 精度与参数契约测试：`tests/python/operators/<platform>/`

生成模型、执行器、输入输出与日志统一放在 `operators/<platform>/test/artifacts/` 下，由 Git 忽略。
