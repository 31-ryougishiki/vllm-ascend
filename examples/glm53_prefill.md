# GLM-5.3 单机 41 层性能测试

这是独立的性能测试分支。默认保留解码层 0–40，其中 3 层为稠密层，38 层为 MoE。保留输入嵌入、末尾归一化和输出头，不启用 MTP。不改写权重目录。切回完整模型的分支后再做精度和端到端对比。

## 启动

在已安装本分支和匹配版本 vLLM 的 Ascend 容器中运行。准备一台 8 卡双 die 节点，进程可见 16 个逻辑设备。多网卡环境沿用原有的 LOCAL_IP 和 NIC_NAME。脚本打印实际导入的插件文件路径。

```bash
cd /workspace
bash /vllm-workspace/vllm-ascend/examples/glm53_prefill.sh /models/GLM-5.3-W8A8C8 auto 8000
```

将模型路径换成完整的 78 层权重目录。第二个参数可选 `auto`、`41`、`38` 或 `36`。自动模式先启动 41 层，只有进程在服务就绪前因明确的设备显存或 KV 容量错误退出，才会依次尝试 38 和 36 层。进程被信号终止、配置错误、通信失败和服务就绪后退出均不降层。固定层数可用于重复跑分。

脚本清除旧的 PP 分层，使用 PP1、TP1、PCP16、EP、EPLB、INT8 KV、FlashComm1 和 FULL_AND_PIECEWISE。最长请求 135,000 token，每步上限 16,384。直接运行原双机命令时必须去掉 MTP、双机参数和旧的 41/37 分层，并改为 PP1。

## 核验

确认启动日志的 `GLM-5.3 benchmark only` 提示和实际层数。检查 KV 缓存容量和图捕获结果，再发送一次请求。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm5","prompt":"Hello","temperature":0,"max_tokens":1}'
```

用实际长请求复核缓存容量。41 层的单次完整 forward 应有 41 次 QSFA，38 次 MegaMoe，采用原版索引配置时有 12 次 QLI。单机增加了输出头，比较原 PP0 时要采用相同的 forward 起止位置。不要把截断模型的吞吐等同于完整模型的吞吐。

## 已验证范围

CPU 侧已检查层号、配置数组截断、MTP 排除、混合权重分片过滤和启动脚本回退。依据公开 GLM-5.3 配置和权重索引检查了三个层数。尚未在 NPU 上验证 dummy 或 W8A8C8 实际加载、图捕获、EP、FlashComm1、可用上下文长度及请求响应。脚本中的 135,000 是配置目标。
