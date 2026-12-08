# 单任务与批量 Skill 生成

本地路径约定：CLI 参数相对于运行目录，结果 JSON 的文件引用相对于该 JSON 所在目录。修订和跨阶段复制路径时重新换算。`batch.json` 的 `inputs` 保留原 manifest 快照，快照内部路径仍以 `manifest` 所指文件目录为基准。

在模块二目录运行，指定模块一输出的一份 schema 2.0 分析报告，或包含这些报告的目录。旧版 1.1 报告不再由生成入口接受，历史文件保留原样。

```bash
uv run --locked python -m minisweagent.run.synthesize_skills \
  --input ../results/experience-extraction/verified130-differ20-v1/astropy__astropy-13977.analysis.json \
  --output-dir ../results/skill-synthesis/verified130-differ20-v1
```

生成提示词为 v6.1，独立审核为 v2.2。英文生成提示词位于 `src/minisweagent/synthesis/agent.py`，中文阅读版见 [生成提示词](skill_synthesis_prompt.zh.md) 和 [独立审核提示词](skill_review_prompt.zh.md)。

新版输入的经验使用 `id/title/finding/rationale/comparison_ids/boundaries`。对比包含 `topic`；证据与不确定性从经验关联的对比传入。生成器据此编写 `title/trigger/action`，不要求第一阶段预先提供操作步骤。本轮不增加旧报告转换或兼容分支。

生成和复审默认使用配置中的 DeepSeek 模型。可用 `--model` 覆盖生成模型，`--config` 提供 YAML 配置，`--output-dir` 改变产物根目录。若需要单独指定审核模型，在 YAML 中设置 `review_model.model_name`。审核配置覆盖生成配置的同名字段。凭据通过环境变量提供。

生成器逐条提交保留或跳过的决定，每个 lesson ID 恰好出现一次。保留条目需要有可执行的排查、比较或验证步骤，并把核心修改位置和实现交给回放 Agent 判断。跳过需要提供内部原因。正文默认英文。

独立复审读取报告、逐条决定和实际准备投放的完整 Markdown，检查依据、可操作性和整份文本是否透露核心解法。退回后允许重新生成并复审一次。每次生成独立使用配置的步数和费用上限，每次复审使用独立上下文，限一次模型调用。全部跳过时也会审核理由。

输出直接写入 `<output-dir>/<task_id>/`，任务 ID 来自报告的 `pair.task_id`。时间戳和 UUID 只保存在 `generation.json` 的 `run_id` 和 `source_namespace` 中，筛选通过显式 namespace 生成来源 ID，不再依赖文件夹名称。

批量生成时，在同一运行目录执行：

```bash
uv run --locked python -m minisweagent.run.synthesize_skills \
  --input-dir ../results/experience-extraction/verified130-differ20-v1 \
  --output-dir ../results/skill-synthesis/verified130-differ20-v1 \
  --skip-completed
```

`--input` 与 `--input-dir` 必须且只能指定一个。目录入口只读取本层的 `*.analysis.json`，按文件名排序串行执行；`--task <任务ID>` 可限定单题。启动前校验报告与任务 ID 唯一性。

`--skip-completed` 核对输入报告哈希、运行设置指纹、生成/审核提示词版本及完成产物；匹配的 generated 或 no_replay_skill 才能跳过。Skill 内容变化、设置变化、缺文件、失败或不匹配结果均报错且不覆盖。历史结果未记录完整运行设置，不补造设置指纹，因此不会被自动当作匹配结果复用。

单题执行失败后保留诊断并继续其他题，不新增自动重试；最终有失败则退出码为 1。已有失败结果需要人工检查并显式指定未占用的输出位置，不删除历史诊断。批次根目录的 `summary.json` 每题结束后更新，记录本次命令范围内的输入/输出相对路径、完成/跳过/失败及计数；指定 --task 时只汇总该题，不覆盖各题原件。命令最后打印批次根目录。

定向修订仍使用 `--output-dir ../results/skill-synthesis/<来源>-v1/v1.1/<任务ID>`，不另建外层修订批次。

- `SKILL.md` 只在审核通过且至少保留一条经验时发布。回放 Agent 只加载此文件。
- `generation.json` 保存源报告摘要及哈希、模型及提示词版本、逐条决定和审核结果。`skills` 只记录实际发布的条目，顺序和 Markdown 一致。
- `trajectory.json` 和 `review-trajectory.json` 分别记录生成和审核。修订轮次使用带 `-2` 的文件名。这些文件供实验分析。
- `generated` 表示已发布，`no_replay_skill` 表示所有跳过决定已通过复审。生成失败、审核失败和两次均被退回时，命令报错并留下状态记录。

首轮六题可使用同一题面、模型、运行预算和可见文件范围，对比无 Skill 与受限 Skill 两组。记录通过情况，并检查回放是否实际执行了 Skill 中的诊断步骤，以及诊断结果是否影响后续定位。全部跳过的任务单独记录覆盖情况。

## 回放后的逐条筛选

在模块二目录运行：

```bash
uv run --locked python -m minisweagent.run.refine_skills select \
  --manifest ../data/processed/verified130-differ20-v1/selection-input/manifest.json \
  --output-dir ../results/skill-synthesis/verified130-differ20-v1/selection \
  --task django__django-12308
```

去掉 `--task` 可以筛选清单中其余通过正式评测的任务。已有结果会复用；同一个输出目录只接受同一批次快照。每题输出 `selection.json` 和轨迹，`batch.json` 记录完整待筛选题集。模型逐条提交 keep/drop 及理由和证据，keep 至少需要原失败轨迹与回放轨迹的动作引用。

挑选提示词为 `1.0`，见 [完整中文阅读版](skill_selection_prompt.zh.md)。保留要求同时满足行为对应、相关比较和可观察作用，允许零条保留；只挑选、不改写，组合贡献无需单条独立成功。`selection.json` 顶层记录 `prompt_version`。

筛选默认 16 步，一次批量读取最多六处证据。CLI 支持 `--model`、`--config`。输入为已有预处理索引和 SQLite，不自动执行回放。

**跨题泛化已迁入 Agent 3。模块二不再提供 `generalize` 子命令。** 将整个筛选目录显式传给第三阶段，已有历史 `batch.json`、`selection.json` 可直接使用。入口和新命令见 `mini-swe-agent-governance/docs/usage/skill_governance.md`。

## 失败回放后的定向修订

使用与 select 相同格式的清单，任务的 passed 必须为 false，skill_dir 指向该次实际加载的 Skill 目录。每个任务可用 replay 指定相对于清单目录的索引文件路径，例如 index/mini/<task_id>.json；省略时沿用 replay_index/codex/<task_id>.json。三份轨迹先经现有预处理流程生成索引及输出库。运行目录为模块二。

```bash
uv run --locked python -m minisweagent.run.refine_skills repair \
  --manifest ../data/processed/verified130-differ20-v1/selection-input/manifest.json \
  --task django__django-15098 \
  --output-dir ../results/skill-synthesis/verified130-differ20-v1/v1.1/django__django-15098
```

模型可使用 read_steps、read_action_output，以及一次最多六处的 read_evidence。索引含评测信息时，报告和日志行数进入上下文，可用 read_evaluation_output 按 1-based 闭区间读取数据库中的精简日志。诊断中的日志行号写入理由，行为证据仍引用动作编号。trajectory_ids 提供可查询的 ID 到角色的映射，重名轨迹使用角色前缀。

repair.json 保存每个 E 编号条目的 keep、revise 或 refer_to_agent1 决定、理由和证据。只有 revise 时导出新的 SKILL.md，其他条目保留原文。模型输入只包含三次运行轨迹和原 Skill，以及程序生成的条目编号、轨迹标识和修订状态。评测结果随轨迹提供，详细日志通过工具读取。`generation.json` 仅供程序保留来源映射，不向模型传入它或原始经验报告。最终失败原因可以保持未确定。此次为一次模型分析中的定向修订，尚未经过真实回放验证。英文修复提示词版本为 `1.1`，`repair.json` 记录 `prompt_version`；[中文阅读版](skill_repair_prompt.zh.md)说明任务、工作流、判断条件与输出格式。

再次回放修订版时，将新清单的 skill_dir 指向该修订目录，并保留同目录 repair.json。该候选再次失败时运行 repair 将只诊断或转交，状态为 discarded，不再发布修订版。每次运行使用新的输出目录。

### 修订后继续筛选

修订目录同时输出 `generation.json`，记录原报告来源、条目与 lesson 的映射、父版本哈希和新 Skill 哈希；显式 source_namespace 绑定修订正文，保留父候选的来源记录。回放修订版时，新建外部回放清单，将 `skill_dir` 指向修订目录。

- 修订版正式评测通过：在新的筛选输出目录运行 `select`，读取修订正文并保留原 lesson ID。
- 修订版再次失败：运行 `repair` 只诊断或记录上游复核意见，写 `status=discarded`，不再输出 Skill。不会删除历史文件。
- 旧候选没有 `generation.json` 时，用 E 编号建立稳定的内部映射；有来源记录时沿用原 lesson ID。修订正文只用于新版本，不覆盖原文件。

一次修订限制仍依赖保留修订目录中的 `repair.json`。`refer_to_agent1` 仅记录意见，不自动启动 Agent 1。修订没有独立复审，实际效果由外部回放验证。

零经验分析报告合法：生成入口写 `no_replay_skill` 和空决定、空条目，不调用模型、不输出 SKILL.md。非空报告全部跳过时，仍需要独立审核。
