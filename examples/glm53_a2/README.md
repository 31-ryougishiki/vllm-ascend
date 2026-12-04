# 单机 A2 部署 GLM-5.3 减层模型

本例用单机 8 张 Atlas A2（每卡 64 GB）验证真实量化权重的加载、prefill 和 decode。默认保留前 8 个 decoder 层（3 个 dense 层和 5 个 MoE 层），关闭 MTP。截断会改变模型输出，生成质量和吞吐均不能代表完整模型。

## 准备运行环境

使用 A2 版 vLLM-Ascend 容器，如 `quay.io/ascend/vllm-ascend:nightly-main`。按上游 A2 安装说明向容器暴露 8 张 NPU，并挂载原始模型目录和可写的输出目录。容器内运行 `npu-smi info` 确认卡数和可用显存。这个分支只添加部署示例，可直接使用与此次 main 兼容的镜像内置引擎。[上游 A2 容器示例](../../docs/source/tutorials/models/GLM5.2.md#4-installation)

```bash
git clone --single-branch --branch feat/glm53-a2-reduced-layers \
    https://github.com/31-ryougishiki/vllm-ascend.git
cd vllm-ascend/examples/glm53_a2
```

## 裁剪本地权重

源目录需要包含 ModelSlim 的 `quant_model_description.json`、safetensors 索引、对应分片和 tokenizer。公开的 A2 权重为 [Eco-Tech/GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8)。已有同架构的 W8A8 权重时，将源路径替换为自己的目录。

```bash
python prepare_checkpoint.py /models/GLM-5.3-W8A8 /models/glm53-8l --layers 8
```

输出路径应为源目录之外的新目录。工具按索引读取所选张量，写出独立的权重分片、索引、逐层配置、量化描述和 tokenizer，并保留全局权重及 QuaRot 附件。为输出张量预留磁盘空间。若调整层数，请使用新的输出目录。

## 启动并验证

普通 W8A8 使用引擎的默认 KV cache 数据类型。

```bash
bash serve.sh /models/glm53-8l
```

若源权重为上述公开的 W8A8C8，请用以下命令启动，显式指定 attention 和 indexer 的 int8 缓存。

```bash
bash serve.sh /models/glm53-8l --kv-cache-dtype int8 --attention-config '{"indexer_kv_dtype":"int8"}'
```

服务就绪后，在同一容器的另一终端运行以下请求。模型列表应包含 `glm53-reduced`，第二个请求应返回含 `choices` 和生成 token 数的响应。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"glm53-reduced","prompt":"Hello","max_tokens":8,"temperature":0}'
```
