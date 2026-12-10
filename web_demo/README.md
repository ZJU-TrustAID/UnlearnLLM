# 独立训练 Demo

在工具包根目录运行：

```bash
bash setup.sh
conda activate unlearning-toolkit
python web_demo/server.py
```

浏览器访问 `http://127.0.0.1:8770`。可通过 `--host`、`--port` 调整服务地址。原 `unlearning-online` 和 `python -m unlearning_toolkit.online_server` 保留兼容。

独立页显示标题、重置和语言切换，Hub 内嵌隐藏独立顶栏。刷新会恢复表单并查询已有任务，不自动重复训练。重置只恢复本工具表单，运行中禁用；清空日志与停止训练分别操作。停止网页服务时会停止其管理的训练进程组。

网页中 RMU 固定使用表征 MSE，不提供禁用保留项的选项。保留强度独立设置，RMU 不支持 LoRA。切换普通方法后恢复之前的 CE/KL/禁用选择。

完整配置、Python 与 CLI 用法见 [使用指南](../docs/usage.md)。


方法的 YAML、核心参数和强度调节见[方法索引](../README.md#遗忘损失-forget_loss)；数据与独立评估分别见 [TOFU 指南](../docs/benchmarks/tofu.md)和 [MUSE 指南](../docs/benchmarks/muse.md)。
