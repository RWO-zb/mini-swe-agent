# 单任务与批量 Skill 生成

本地路径约定：CLI 参数相对于运行目录，结果 JSON 的文件引用相对于该 JSON 所在目录。修订和跨阶段复制路径时重新换算。`batch.json` 的 `inputs` 保留原 manifest 快照，快照内部路径仍以 `manifest` 所指文件目录为基准。

在模块二目录运行，指定模块一输出的一份 schema 2.0（一对一错）或 2.1（双失败）分析报告，或包含这些报告的目录。旧版 1.1 报告不再由生成入口接受，历史文件保留原样。

```bash
uv run --locked python -m minisweagent.run.synthesize_skills \
  --input ../results/deepseek-v4.1-flash-1017/experience-extraction/verified130-differ20-v1/astropy__astropy-13977.analysis.json \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/verified130-differ20-v1
```

生成提示词为 v6.2，独立审核为 v2.2。英文生成提示词位于 `src/minisweagent/synthesis/agent.py`，中文阅读版见 [生成提示词](skill_synthesis_prompt.zh.md) 和 [独立审核提示词](skill_review_prompt.zh.md)。

新版输入的经验使用 `id/title/finding/rationale/comparison_ids/boundaries`。对比包含 `topic`；证据与不确定性从经验关联的对比传入。生成器据此编写 `title/trigger/action`，不要求第一阶段预先提供操作步骤。本轮不增加旧报告转换或兼容分支。

生成和复审默认使用配置中的 DeepSeek 模型。可用 `--model` 覆盖生成模型，`--config` 提供 YAML 配置，`--output-dir` 改变产物根目录。若需要单独指定审核模型，在 YAML 中设置 `review_model.model_name`。审核配置覆盖生成配置的同名字段。凭据通过环境变量提供。

生成器逐条提交保留或跳过的决定，每个 lesson ID 恰好出现一次。保留条目需要有可执行的排查、比较或验证步骤，并把核心修改位置和实现交给回放 Agent 判断。跳过需要提供内部原因。正文默认英文。

独立复审读取报告、逐条决定和实际准备投放的完整 Markdown，检查依据、可操作性和整份文本是否透露核心解法。退回后允许重新生成并复审一次。每次生成独立使用配置的步数和费用上限，每次复审使用独立上下文，限一次模型调用。全部跳过时也会审核理由。

输出直接写入 `<output-dir>/<task_id>/`，任务 ID 来自报告的 `pair.task_id`。时间戳和 UUID 只保存在 `generation.json` 的 `run_id` 和 `source_namespace` 中，筛选通过显式 namespace 生成来源 ID，不再依赖文件夹名称。

批量生成时，在同一运行目录执行：

```bash
uv run --locked python -m minisweagent.run.synthesize_skills \
  --input-dir ../results/deepseek-v4.1-flash-1017/experience-extraction/verified130-differ20-v1 \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/verified130-differ20-v1 \
  --skip-completed \
  --workers 4
```

`--input` 与 `--input-dir` 必须且只能指定一个。目录入口只读取本层的 `*.analysis.json`，按文件名排序收集，默认串行执行；`--task <任务ID>` 可限定单题。启动前校验报告与任务 ID 唯一性。

`--skip-completed` 核对输入报告哈希、运行设置指纹、生成/审核提示词版本及完成产物；匹配的 generated 或 no_replay_skill 才能跳过。Skill 内容变化、设置变化、缺文件、失败或不匹配结果均报错且不覆盖。历史结果未记录完整运行设置，不补造设置指纹，因此不会被自动当作匹配结果复用。

单题执行失败后保留诊断并继续其他题，不新增自动重试；最终有失败则退出码为 1。已有失败结果需要人工检查并显式指定未占用的输出位置，不删除历史诊断。批次根目录的 `summary.json` 每题结束后更新，记录本次命令范围内的输入/输出相对路径、完成/跳过/失败及计数；指定 --task 时只汇总该题，不覆盖各题原件。命令最后打印批次根目录。

定向修订仍使用 `--output-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/<来源>-v1/v1.1/<任务ID>`，不另建外层修订批次。

- `SKILL.md` 只在审核通过且至少保留一条经验时发布。回放 Agent 只加载此文件。
- `generation.json` 保存源报告摘要及哈希、模型及提示词版本、逐条决定和审核结果。`skills` 只记录实际发布的条目，顺序和 Markdown 一致。
- `trajectory.json` 和 `review-trajectory.json` 分别记录生成和审核。修订轮次使用带 `-2` 的文件名。这些文件供实验分析。
- `generated` 表示已发布，`no_replay_skill` 表示所有跳过决定已通过复审。生成失败、审核失败和两次均被退回时，命令报错并留下状态记录。

首轮六题可使用同一题面、模型、运行预算和可见文件范围，对比无 Skill 与受限 Skill 两组。记录通过情况，并检查回放是否实际执行了 Skill 中的诊断步骤，以及诊断结果是否影响后续定位。全部跳过的任务单独记录覆盖情况。

## 回放后的逐条筛选

在模块二目录运行：

```bash
uv run --locked python -m minisweagent.run.refine_skills select \
  --manifest ../data/verified130-differ20/replay/v1/r1/processed/with-test-results/manifest.json \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/verified130-differ20-v1/selection \
  --task django__django-12308
```

去掉 `--task` 可以筛选清单中其余通过正式评测的任务。已有结果会复用；同一个输出目录只接受同一批次快照。每题输出 `selection.json` 和轨迹，`batch.json` 记录完整待筛选题集。模型逐条提交 keep、support、uncertain 或 drop，附 contribution、supports、理由和证据。keep 和 support 至少需要原失败轨迹与回放轨迹的动作引用。

挑选提示词为 `1.2`，见 [完整中文阅读版](skill_selection_prompt.zh.md)。keep 要求明确的增量贡献，support 通过 supports 指向同题的一条 keep，uncertain 暂存，drop 排除，允许零条保留；只挑选、不改写，组合贡献无需单条独立成功。`selection.json` 顶层记录 `prompt_version`。

### 全错任务的联合成功回放筛选

`mode=both-failed` 的任务可使用 `replays`，每题提供一条或两条官评成功回放，Skill 目录只指定一次：

```json
{
  "task_id": "example-task",
  "skill_dir": "相对于manifest的Skill目录",
  "replays": [
    {
      "baseline_role": "failure_a",
      "replay": "index/mini/example-task.json",
      "baseline_report": "原始Mini报告.json",
      "replay_report": "Mini回放报告.json"
    },
    {
      "baseline_role": "failure_b",
      "replay": "index/codex/example-task.json",
      "baseline_report": "原始Codex报告.json",
      "replay_report": "Codex回放报告.json"
    }
  ]
}
```

这里假定清单中的failure_a属于Mini、failure_b属于Codex；实际以pairs指定的原始轨迹为准。只有一方成功时只提供它。程序在调用模型前检查列表长度、基线角色是否重复、原始与回放agent是否一致，以及每个回放的`resolved=true`。原有单回放`baseline_role/replay`及部分改善准入保留；repair仍使用单回放清单。

两条原始失败轨迹均保留，新回放角色固定为`replay_a/replay_b`，分别对应`failure_a/failure_b`。全错提示词为`both-failed-1.3`，要求逐回放对照后，每条Skill只提交一个决定。任一回放有明确增量贡献即可 keep，不要求双方采用；每个 keep 或 support 必须引用至少一组同agent原始/回放动作，不接受仅有`failure_a + replay_b`的错配。分歧、适用条件及误导证据在理由中说明。

每题仍输出一份`selection.json`；`replay_baselines`保存角色配对，`replay_progress`按回放角色保存各自测试比较，`trajectories`分别绑定索引与数据库。source_id、条目正文、Skill哈希和第三阶段所需字段保持原有格式，第三阶段读取器无需修改。原始报告缺失的测试状态仍保留missing，不从空报错推断测试结果。

联合分析的完整`tests_status`留在索引/原报告中供程序准入比较，不逐轨迹重复放进模型输入。模型仍获得官方结论、逐回放改善/回退/缺失记录和失败日志读取入口；动作、补丁和原始文件不截断。输入仍受`max_input_chars`约束，较长批次可通过独立配置调整，不改变全局默认值。

筛选默认 16 步，一次批量读取最多六处证据。CLI 支持 `--model`、`--config`。输入为已有预处理索引和 SQLite，不自动执行回放。

**跨题泛化已迁入 Agent 3。模块二不再提供 `generalize` 子命令。** 将整个筛选目录显式传给第三阶段，已有历史 `batch.json`、`selection.json` 可直接使用。入口和新命令见 `mini-swe-agent-governance/docs/usage/skill_governance.md`。

## 失败回放后的定向修订

使用与 select 相同格式的清单，任务的 passed 必须为 false，skill_dir 指向该次实际加载的 Skill 目录。每个任务可用 replay 指定相对于清单目录的索引文件路径，例如 index/mini/<task_id>.json；省略时沿用 replay_index/codex/<task_id>.json。三份轨迹先经现有预处理流程生成索引及输出库。运行目录为模块二。

```bash
uv run --locked python -m minisweagent.run.refine_skills repair \
  --manifest ../data/verified130-differ20/replay/v1/r1/processed/with-test-results/manifest.json \
  --task django__django-15098 \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/verified130-differ20-v1/v1.1/django__django-15098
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


## 双失败样例

预处理流程复用。第一阶段以 `--mode both-failed` 生成 schema 2.1 报告，生成入口和审核流程与一对一错共用。双失败经验保留应避免的行为和条件；替代方案需要来源证据。

筛选 manifest 顶层增加 `"mode": "both-failed"`，pairs 文件每题使用 `task_id/failure_a/failure_b`，两个路径相对于 pairs 文件。每个批次只回放同题的一个指定 agent，两边都验证时分别保存两个批次。

manifest 示例（所有路径相对于 manifest 文件）：

```json
{
  "mode": "both-failed",
  "pairs": "pairs.json",
  "original_db": "outputs.sqlite",
  "replay_db": "replay/outputs.sqlite",
  "tasks": [{
    "task_id": "example-task",
    "baseline_role": "failure_a",
    "replay": "replay/index/codex/example-task.json",
    "baseline_report": "../../../../original/raw/codex/example-task/report.json",
    "replay_report": "../../raw/codex/example-task/report.json",
    "skill_dir": "../../../results/deepseek-v4.1-flash-1017/skill-synthesis/example-v1/example-task",
    "passed": false
  }]
}
```

`baseline_role` 指定被回放 agent 自己的原始轨迹，取 failure_a 或 failure_b。`replay` 显式指定回放索引。`baseline_report/replay_report` 可选，指向原始官评报告；Verified 索引省略 PASS_TO_PASS 成功清单时应提供这两个字段。Pro 索引含完整指定测试状态时可直接比较。

筛选侧比较固定 FAIL_TO_PASS 与 PASS_TO_PASS 测试。整题通过，或至少一个原失败目标测试转为通过且原通过测试均保持通过，进入逐条筛选。状态缺失记 incomparable；新增失败记 regressed；没有改善记 unchanged。双失败模式的整题判定读取实际评测 resolved，不使用手填 passed 计算准入。

`batch.json.replay_progress` 记录所有任务的进步结果，包括未准入任务；每题 selection.json 保存模式、baseline_role 和进步记录。改善、回退和缺失项保留具体测试名。原报告路径在 batch 的 inputs 快照中保留。

双失败筛选提示词版本 both-failed-1.3，中文见 [双失败筛选提示词](skill_selection_both_failed_prompt.zh.md)。每条 keep 要求基线错误、回放遇到适用条件并改变处理，以及后续可观察的增量贡献；引用基线角色和 replay 的动作。未遇到触发条件时，单纯没有重犯错误不足以保留。部分测试改善只负责准入，条目继续逐条判断。

筛选结果格式可直接交第三阶段，泛化入口不变。repair 同样读取双失败角色，沿用一次定向修订；回放仍未整题通过时，passed 填 false。所有模型运行由用户按既有入口启动。

## 按题并发

生成入口synthesize_skills和筛选入口refine_skills select均支持`--workers N`，默认1。生成的每个工作任务负责同一题的生成、审核和已有修订流程，审核仍等待候选完成。筛选按题并发，读取、标准和已有selection.json跳过规则不变。单题repair和第三阶段不增加该参数。

各题独立配置、模型、环境和输出目录，主线程写共享summary.json，按输入顺序记录本次完成/跳过/失败。单题失败保留诊断并继续，结束后有失败返回非零状态，不增加自动重试。batch.json仍保留原manifest快照，不保存运行时并发状态；筛选无符合条件的任务时不发起模型请求。重复任务在调度前报错。

例如在原有筛选命令末尾添加`--workers 4`即可。更换并发数不会改变模型设置指纹、提示词、审核次数或已有完成结果的复用条件。三个环节分别由用户启动，不自动串联。
