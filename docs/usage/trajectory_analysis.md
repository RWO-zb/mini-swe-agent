# 经验提取

在第一阶段 worktree 内运行。默认 `--mode contrastive` 使用原一对一错提示词和 schema 2.0，pairs 每题包含 task_id、success、failure。

双失败使用 `--mode both-failed`，自动选择 trajectory_analysis_both_failed.yaml（both-failed-1.2），输出 schema 2.1。`--config` 可覆盖配置路径。两种模式各用独立批次输出。

```bash
uv run --locked python -m minisweagent.run.analyze_trajectories \
  --mode both-failed \
  --workers 4 \
  --pairs ../data/example-both-failed/original/processed/errors-only/pairs.json \
  --db ../data/example-both-failed/original/processed/errors-only/outputs.sqlite \
  --output-dir ../results/deepseek-v4.1-flash-1017/experience-extraction/example-both-failed-v1
```

pairs 示例，路径相对于 pairs 文件：

```json
[{"task_id": "example-task", "failure_a": "index/codex/example-task.json", "failure_b": "index/mini/example-task.json"}]
```

预处理和读取工具复用。比较字段使用 failure_a_behavior/failure_b_behavior，经验字段继续使用 finding/rationale/comparison_ids/boundaries。分析提取条件、应避免的行为及证据支持的后果，允许单侧错误和零条经验。报告记录 mode、轨迹身份和提示词版本；--skip-completed 沿用完成报告匹配检查。一对一错提示词版本为 1.7.3。

英文提示词及中文阅读稿分别在 src/minisweagent/config/trajectory_analysis_both_failed.yaml 和 trajectory_analysis_both_failed.zh.md。生成阶段共用第二阶段入口。

Pro预处理只提供失败报错，不提供evaluation结构化字段或通过名单。第一阶段按pairs角色接受成败标签，evaluation_included按是否存在evaluation_output记录；空正文不代表成功。read_evaluation_output和证据schema保持不变。Verified原有结构化评测继续保留。

2026-12-10调整后的提示词为1.7.3 / both-failed-1.2；已有报告不改写。新分析使用独立输出版本；旧版本报告不会由--skip-completed当作新版复用。旧报告中的评测行号指向当时正文，不对应已更新日志。

## 按题并发

`--workers N`控制同时处理的题数，默认1保持串行。每题独立创建模型和环境，单题内部的证据读取与分析顺序不变。只读SQLite继续共用。重复task_id在启动前报错。

主线程每题结束后更新summary.json，按输入顺序列出本次完成、跳过和失败；某题异常或未提交时保留轨迹和错误，继续其他题，结束后有失败则返回非零状态。--skip-completed继续按原规则检查报告，仅summary反映本次续跑状态。并发数不写入模型设置或改变提示词。建议先使用4；不自动重试、不自动启动后续阶段。
