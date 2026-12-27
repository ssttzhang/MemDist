# 本地测试与打包

在源码根目录使用 Python 3.12。标准开发依赖包含 AutomationBench token 计数测试所用的真实 tokenizer。

```bash
python3.12 -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pip check
python -m pytest -ra
```

如需运行 MoE 优化器和分布式状态测试，在此开发环境中补装 CPU Torch。
分布式测试需要本地回环套接字。在 Linux 上，以下命令可让其使用回环接口。

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo python -m pytest -ra
```

可选的 WebShop 一致性测试比较随附模拟器与外部参考实现。
请在包含参考源码检出目录、Java 11 和已准备好的 WebShop 索引的环境中，
设置 `MEMDIST_WEBSHOP_ASSET_ROOT` 和 `MEMDIST_WEBSHOP_LEGACY_ROOT`。
该外部检出目录仅用于这项测试。

## 构建与检查安装包

```bash
python -m build
```

在新环境中安装生成的 wheel，然后在源码检出目录之外运行以下命令。

```bash
for benchmark in alfworld webshop scienceworld automationbench; do
  for size in 9b moe 27b; do
    memdist plan --benchmark "$benchmark" --size "$size" >/dev/null || exit 1
  done
done
```

CPU 测试覆盖选择、记忆访问、任务标识、配置和训练命令构造。
命令测试检查初始及恢复训练的 SFT 代码块，不启动策略服务器。
[安装指南](environment.md)中的 GPU 和模拟器检查覆盖其余步骤。
