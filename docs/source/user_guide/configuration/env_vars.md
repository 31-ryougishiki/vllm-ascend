# Environment Variables

vllm-ascend uses the following environment variables to configure the system:

For `ASCEND_RT_VISIBLE_DEVICES` and its interaction with `--device-ids`, see
[NPU Device Selection](device_selection.md). The visibility variable is a runtime
setting and remains supported alongside explicit device selection.

**Note:** Some environment variables are being migrated to `--additional-config` options. These environment variables are still supported during the migration period, and it is recommended to use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

KV stage profiling can also run in a standalone SDK probe or the example PD proxy. These processes configure their logging before an engine exists. Set `VLLM_ASCEND_KV_STAGE_TIMING=1` to emit `KV_STAGE` records. Set `VLLM_ASCEND_KV_TRACE_PREFIX` to a nonempty request-ID prefix for model-runner batch spans. To trace the example proxy, pass `--trace-kv-requests` and provide a matching `X-Request-Id` header. Each batch span includes the matching IDs and batch size. Durations use the host clock and can overlap across threads and ranks.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}
