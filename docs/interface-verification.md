# 统一调用接口与独立 Demo 验证

日期：2026-12-09。

## 本次变更

- `Unlearner` 高层接口支持 YAML、Python 字典、显式参数，统一生成既有 ExperimentSpec；不复制训练算法。
- 对外 loss 配置：GA、NPO、SimNPO、ME、DPO、IDK、RMU，以及 CE/KL retain。RMU 提供 `layers`、`steering_coeff`、`retain_weight`。
- 显式参数优先于 YAML，再补方法默认值；未指定与 None 区分；loss 对象整体替换对应损失组。RMU 明确的 CE/KL/LoRA/full 冲突报错，不静默改写。
- RMU 默认固定 activation MSE，retain_loss=None/null/none 禁用；禁用后不加载 retain 数据，也不为该项构建参考。NPO/DPO 本身需要参考，不因禁用 retain 改变。
- 高层训练使用受管子进程，日志回调、取消和 close/with 支持；正常、异常、回调失败均清理自己启动的进程组。
- CLI 训练只接受 `--config`。学习率、GPU、loss 和输出冲突策略均在 YAML；resolve/validate 是可选辅助操作，不训练。
- CLI/Python 模型与 tokenizer 按幻觉非网页方式使用 HF 默认缓存；仅显式 local_dir 使用指定目录。网页/Hub 原有共享模型目录仍由 training_config 生成。
- `BenchmarkEvaluator.from_output` 读取训练配置识别 benchmark/划分，不根据模型名称猜测；参考评估资源仍明确提供。
- 独立 `web_demo/server.py`、标题/重置/语言顶栏、Hub 隐藏顶栏；RMU 默认/禁用切换、普通 CE/KL/禁用、示例参数填充、刷新任务重连与窄屏。
- 服务 SIGTERM/Ctrl+C 收尾停止其拥有的训练进程，既有模块和命令入口保留。

## 验证结果

**373 passed，2 skipped**，无后台线程异常（将 PytestUnhandledThreadExceptionWarning 当作失败）。跳过项是需显式启用的 GPU dispatch 专项与独立目录下无共享前端参考 checkout 的一致性测试。

```bash
USE_TF=0 \
TOFU_OFFICIAL_CHECKOUT=/tmp/unlearn-tofu-reference \
MUSE_OFFICIAL_CHECKOUT=/tmp/unlearn-muse-reference \
python -m pytest tests -q -ra \
  -W error::pytest.PytestUnhandledThreadExceptionWarning
```

真实 CPU worker 训练检查：普通 NPO 一步保存和重载，RMU 禁用 retain 后在 retain 文件缺失时仍能完成；取消和日志回调异常后无残留 worker。全部使用测试生成的微型模型/本地数据，本次未执行真实 7B 训练、下载模型或占用 GPU。

既有七种方法及完整模型/LoRA/native_local 训练测试通过，TOFU/MUSE 评估回归通过。非网页评估默认 HF 缓存的边界和显式 weight-only local_dir + 独立 tokenizer 分别测试。

浏览器：

- `console.browser.cjs`：七种方法、参数、配置预检、提交/停止、Hub 配置回传、持久化和中英文/独立/嵌入/移动布局。
- `standalone.browser.cjs`：中英顶栏和重置、RMU None/恢复、NPO/RMU 示例填充、刷新保留表单、运行中禁用重置、刷新只接回原任务且不重提、移动端无水平溢出。

额外真实进程检查：临时网页服务持有一个训练进程和其子进程，向网页发送 SIGTERM 后网页正常退出，训练进程组不再运行。

## 影响边界

训练损失公式、benchmark 数据内容和模型更新计算没有修改。公共解析和兼容检查在既有引擎之前执行；低层 RMU 的 activation_mse 配置继续用于保存/重载和旧 YAML，公开 retain_loss 对象入口仅允许默认或禁用。

显式传给网页/Hub 的 RMU retain_loss=ce/kl 从以前忽略改为报错；原前端正常选择 RMU 会发送固定 activation_mse，新增 none 表示禁用。chapter.yaml 默认 retain_loss 改为 default，需重启 Hub 才会重读清单。

新独立页面为 http://127.0.0.1:8770（已启动），接口健康且无推理。测试服务器 18793 仅用于浏览器验证，测试接口拦截不提交真实训练。配置校验/示例按钮不会加载模型。

示例：`examples/train_npo.yaml`、`examples/train_rmu.yaml` 已通过 config-only 校验；`examples/train_python.py` 是真实训练示例，需选定可用模型和 GPU 后使用。


终端英文输出调整（2026-12-09）：安装/启动提示、CLI 帮助、阶段/训练进度、报告标题和保存提示统一使用英文；网页请求翻译与默认界面语言不变。用户及模型原文不翻译。验证 guard 219 passed（7 deselected：GPU 专项和既有共享模板检查），unlearning 374 passed（2 skipped）；额外检查中文请求内的终端输出仍为英文，退出终端上下文后中文翻译保持正常。
