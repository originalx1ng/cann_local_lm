# 可选编译虚拟机

`vm/` 保存 VMware Ubuntu 编译虚拟机的创建、配置和连接脚本。虚拟机不是必需条件，有兼容的 Linux/CANN 环境时可直接使用模型脚本。

| 内容 | 位置 | 入库 |
|---|---|---|
| 创建、配置、连接、镜像下载脚本 | `create.ps1`、`prepare.py`、`connect.ps1`、`ssh-vmware.py`、`fetch.py` | 是 |
| 离线 apt 包补齐脚本、Python 依赖 | `fetch-apt.py`、`requirements.txt` | 是 |
| 磁盘、OVA、cloud-init seed、日志 | `local/ubuntu/`、`local/*.ova`、`local/seed.iso` 等 | 否 |
| SSH 密钥、known_hosts | `local/auth/` | 否 |
| 构建辅助资料、旧主机验证结果、缓存 | `local/output/`、`local/torchair-src/`、`local/seed-tools/` | 否 |

Gemma/Qwen 模型资源已从 VM 输出目录分离到各模型的 `output/`。`local/output/sync-20261208-host-results/` 保留同步时的主机回归证据。

## 创建新实例

1. 安装 VMware Workstation（含 OVF Tool）和 Python。准备 Ubuntu 22.04 amd64 cloud-image OVA，从发布方获取对应 SHA-256。镜像需包含 OpenSSH 与 `open-vm-tools`。
2. 执行 `python -m pip install -r examples/x90_models/vm/requirements.txt`。可用 `fetch.py --url <OVA地址> --sha256 <摘要>` 下载；摘要匹配后才生成正式 `.ova`。
3. 在仓库根目录执行：

```powershell
.\examples\x90_models\vm\create.ps1 -Ova 'D:\images\ubuntu.ova' -Sha256 '<64位SHA256>' -Python '<python.exe>'
```

脚本导入镜像，生成本地 SSH 密钥、cloud-init seed、共享配置。默认 6 vCPU、9 GiB 内存、160 GB 可扩展虚拟磁盘，可用 `-Cpus`、`-MemoryMB`、`-DiskGB` 调整。磁盘采用镜像导入后的实际磁盘文件；扩容完成后由 cloud-init 扩展根分区。拒绝覆盖已有 `local/ubuntu/`，不自动安装 CANN 或启动编译。

4. 用 VMware 打开 `local/ubuntu/build.vmx` 并开机，等 cloud-init 完成后连接：

```powershell
.\examples\x90_models\vm\connect.ps1
.\examples\x90_models\vm\connect.ps1 'uname -m; ls /mnt/hgfs'
```

连接通过 VMware vSockets，读取 VMX 中实际 CID，不依赖固定 IP。`-Python`、`-Vmx`、`-Identity` 可覆盖默认位置。新实例创建流程本次做脚本/配置检查，未重新导入整台虚拟机。

## 已有实例迁移

先正常关机，再运行 `python examples/x90_models/vm/prepare.py` 更新主机路径，保留既有初始化信息。只有全新实例才使用 `--initialize`；存在 VMware 锁文件时拒绝修改。

| 客户机共享目录 | 主机内容 |
|---|---|
| `/mnt/hgfs/source` | 当前 `cann_local_lm` 仓库，不再指向旧 `cann-local-lm` |
| `/mnt/hgfs/assets` | `tools/local/build-assets/` |
| `/mnt/hgfs/model` | `gemma4/output/hf/` |
| `/mnt/hgfs/gemma-output` | `gemma4/output/` |
| `/mnt/hgfs/qwen-output` | `qwen3_5/output/` |
| `/mnt/hgfs/models` | 模型脚本所在目录 |
| `/mnt/hgfs/output` | `vm/local/output/`，辅助构建与历史验证资料 |

本次迁移的原 VM 已在新位置重新启动，SSH 及两种模型共享路径已验证。客户机内原构建目录保留；新 Gemma 脚本默认使用 `~/cann-model-build`，不会自动将旧源码快照当作当前版本。
