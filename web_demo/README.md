# 独立训练 Demo

在工具包根目录运行：

```bash
bash setup.sh
conda activate unlearnllm
python web_demo/server.py --port 8770
```

浏览器访问 `http://127.0.0.1:8770`。可通过 `--host`、`--port` 调整服务地址。原 `unlearning-online` 和 `python -m unlearnllm.online_server` 保留兼容。

独立页显示标题、重置和语言切换，Hub 内嵌隐藏独立顶栏。工作台只展示本标签页启动的训练。刷新会恢复表单，并在服务仍保有该任务时恢复状态和日志，不重复提交。其他页面已有训练运行时，本页仍显示未启动，点击启动会提示服务忙，不会接管或停止该任务。

重置会恢复默认表单并清空本页任务记录，不删除训练产物；训练运行时独立页禁用重置。清空日志与停止训练分别操作。停止网页服务时会停止其管理的训练进程组。

「运行设备」按服务的 `CUDA_VISIBLE_DEVICES` 限制列出可选显卡；不勾选时继承服务设置，并不表示禁用 GPU。Apple Silicon 上可选择 `auto`、`mps` 或 `cpu`。`auto` 在 MPS 不可用时回退到 CPU；手动选择 `mps` 则会报错。MPS 训练采用单设备 FP32，仍属实验性功能，建议先以小模型和小批量验证内存及算子兼容性。

「校验配置」会检查本地模型目录、`config.json` 和 `tokenizer_config.json`，不检查权重完整性。相对路径以工具包根目录为准。选择 Hugging Face 来源时，只检查 ID 格式和本地副本，显示复用或下载路径；校验时不联网、不下载。官方 MUSE 模型缺少分词器时，使用 Hugging Face 来源启动训练可将分词器补到模型目录。

网页中 RMU 固定使用表征 MSE，不提供禁用保留项的选项。保留强度独立设置，RMU 不支持 LoRA。切换普通方法后恢复之前的 CE/KL/禁用选择。

完整配置、Python 与 CLI 用法见 [使用指南](../docs/usage.md)。


方法的 YAML、核心参数和强度调节见[方法索引](../README.md#遗忘损失-forget_loss)；数据与独立评估分别见 [TOFU 指南](../docs/benchmarks/tofu.md)和 [MUSE 指南](../docs/benchmarks/muse.md)。
