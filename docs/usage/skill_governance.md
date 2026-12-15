# 技能泛化与验证（Agent 3）

本地路径约定：CLI 参数相对于运行目录，结果 JSON 的文件引用相对于该 JSON 所在目录。读取上游相对路径后，换算为相对于本阶段结果目录的引用。`validation.json` 的 `inputs` 保留原 manifest 快照，快照内部路径仍以 `manifest` 所指文件目录为基准。

在 `mini-swe-agent-governance/`、分支 `agent/skill-governance` 中运行。Python 固定为 3.12.16，独立维护 `.venv` 和 `uv.lock`。不导入其他 worktree 的业务模块，不复制其他阶段的环境或密钥。

```bash
uv lock --check
uv sync --locked --extra dev
```

## 从 Agent 2 接收有效技能

输入是 Agent 2 的筛选目录，内含 `batch.json` 和 `<task_id>/selection.json`。兼容现有历史结果。程序检查批次齐备、任务身份、来源 ID 唯一、必需字段和保留项证据非空。每个 keep 条目恰好进入一个合并组，uncertain 和 drop 不进入泛化。仅顶层 keep 来源参与分组和覆盖检查。supporting_entries 补充所属经验的执行方法、验证和适用条件，保留有价值的内容，不为辅助项单独建组或生成 Skill。来源正文、筛选理由、证据引用及原 Skill 哈希记录在泛化产物中。

```bash
uv run --locked python -m minisweagent.run.govern_skills generalize \
  --selection-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/refined/v1/selection \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-governance/candidates/v1
```

三份英文提示词位于 `src/minisweagent/governance/generalization.py`，合并计划为 `1.1`，泛化和独立审核为 `1.2`。完整中文阅读版：

- [合并计划](skill_merge_plan_prompt.zh.md)：明确等价、包含、独立关系及整组兼容条件。
- [泛化生成](skill_generalization_prompt.zh.md)：逐组保留机制、行动与边界，去除案例及补丁依赖。
- [独立审核](skill_generalization_review_prompt.zh.md)：逐来源检查保真性、兼容性和单条／组合答案泄露。

运行提示词和自然语言输出均为英文。三个环节只提供各自的结构化提交工具，依据提供的来源正文、挑选理由及引用工作，不读取原始轨迹或数据库。泛化不要求扩大适用范围，允许全部独立保留，不设条目数目标。

依次运行合并计划、按组泛化、独立文本审核。只允许 equivalent/containment 合并；其他条目独立泛化。首轮被拒组拆成单条，携带原条件和审核反馈再生成；第二次审核仍拒绝则保留诊断，不输出 SKILL.md。所有阶段保留轨迹及来源映射。

输出：

- `generalization.json`：来源、合并计划、候选、审核过程和状态；`prompt_versions` 分别记录 `plan`、`generalization`、`review` 的版本。`text_approved` 仅表示文本审核通过。
- `SKILL.md`：仅文本审核通过且有保留条目时输出，供外部回放。SHA-256 同时写入 `generalization.json`。
- 模型轨迹：`plan-trajectory.json`、`trajectory.json`、`review-trajectory-1.json`；退回时还有 fallback 和第二次审核轨迹。
- 全批零保留：只写 `status=empty`，不输出 SKILL.md，不进行模型调用或回放验证。

泛化不自动执行回放，也不自动进入下一轮修改。历史 `results/deepseek-v4.1-flash-1017/skill-synthesis/refined/v1/` 等旧产物保持原样；新泛化产物写入第三阶段目录。每次使用新的版本目录，不覆盖已有版本。

## 使用双成功行为库辅助泛化

默认 `behavior_library: null` 关闭检索。Pro100 配置启用修订版 453 条行为，路径相对运行目录。`--selection-dir` 可重复指定，所有输入共同规划。请在本仓库根目录执行。

```bash
uv run --locked python -m minisweagent.run.govern_skills generalize \
  --selection-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/pro100-jsweb/both-failed31/v4/selection \
  --selection-dir ../results/deepseek-v4.1-flash-1017/skill-synthesis/pro100-jsweb/differ7/v4/selection \
  --config src/minisweagent/config/skill_governance_pro100.yaml \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-governance/pro100-jsweb/v4
```

按组用主项和辅助项的 Trigger、Action 查询 context、mechanism、strategy。BM25 跳过本组来源任务和零分项，按得分优先取不同任务，不足 `top_k`（默认 10）再补同题结果。回退拆组后重新检索。生成时可提交空匹配，独立审核复核匹配依据。未新增模型阶段。

`generalization.json` 的 `retrieved_behaviors` 按 `source_ids` 记录候选、匹配与去重后的支持题数。候选编号按库文件行序生成，原条目用 task_id、agent、original_behavior_id 定位。只有 support 进入 support_task_count，boundary 仅解释条件。计数不能代表全库发生率。候选及分析信息不进入回放正文。

## 整组投放与外部回放清单

从 `generalization.json` 获取 `skill_sha256`，将**同一份完整的候选 SKILL.md**投放到所有保留来源对应的去重原任务。任务集合由 `sources[*].task_id` 固定，不允许挑选有利子集。外部执行器负责记录每题实际加载的 Skill 哈希、运行回放、正式评测和轨迹预处理。本模块核对这些记录，无法替代外部执行器对实际投放的确认。

使用现有标准库预处理工具生成回放动作索引和 SQLite 输出库，然后提供以下 JSON 清单。路径相对于清单所在目录解析；也可以使用绝对路径。

```json
{
  "skill_sha256": "替换为候选文件的64位小写SHA256",
  "tasks": [
    {
      "task_id": "django__django-12308",
      "skill_sha256": "替换为该题实际加载文件的64位小写SHA256",
      "status": "completed",
      "passed": true,
      "index": "indexes/codex/django__django-12308.json",
      "db": "outputs.sqlite"
    }
  ]
}
```

每个来源任务一条记录。`passed` 只能是正式评测的 JSON 布尔值，不能用字符串或本地测试结果替代。`status` 可为 `completed`、`pending`、`error`，省略时为 completed。未完成或运行异常时将 passed 设为 null，可通过 error 字段说明原因。缺失任务会记录为待补齐；重复任务、额外任务或哈希不匹配直接报错。

## 回放后的综合判定

```bash
uv run --locked python -m minisweagent.run.govern_skills validate \
  --candidate-dir ../results/deepseek-v4.1-flash-1017/skill-governance/candidates/v1 \
  --manifest ../data/example/replay/v1/r1/processed/with-test-results/manifest.json \
  --threshold 1.0 \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-governance/validation/v1
```

`--threshold` 必填，范围为 0～1，上面的 1.0 仅为示例。阈值应在评测前确定。程序按固定题集计算通过率，模型无法改变分子、分母或阈值。

每道题独立分析完整候选正文、该题来源依据和回放索引；通过 read_steps 和 read_action_output 按需读取步骤与 SQLite 输出。提交可引用的 S1、S2 等编号按候选记录中 skills 的顺序生成。观察到技能采用必须引用回放动作；实质性缺陷必须指明技能编号、理由和动作，程序核对编号与动作存在。是否存在语义缺陷仍由模型判断。

验证产物为 `validation.json` 和每题的 `<task_id>.trajectory.json`：

| 状态 | 含义 | 最终发布 |
|---|---|---|
| incomplete | 缺任务、标签、索引、输出库或回放未正常完成 | 否；通过率为 null，先补齐结果 |
| reviewing | 已开始逐题审查；异常中断时保留已完成记录 | 否 |
| rejected | 未达到阈值，或发现有证据支持的实质性技能缺陷 | 否 |
| inconclusive | 达到阈值且未报告缺陷，但轨迹不足以完成判断 | 否 |
| accepted | 达到阈值，所有任务审查接受且无实质性缺陷 | 输出 `final/SKILL.md` |

不自动修订或再次回放。补齐输入或重跑时选择新的验证目录，保留旧记录。模型预算或输入长度耗尽时命令报错、保留轨迹和 reviewing 状态，不发布最终文件。

技能未被采用不自动构成缺陷；通过正式评测也不自动证明技能被采用。这里验证泛化后在原任务上的保真性，不能单凭此结果声称跨任务迁移或独立因果收益。独立题集上的迁移实验另行开展。

## 配置和验证

两个子命令均支持 `--model`、`--config`。默认配置为 `src/minisweagent/config/skill_governance.yaml`，模型为 deepseek/deepseek-flash，每次运行默认 16 步、费用上限 3.0。泛化的各阶段及各题验证分别消耗预算，实际总成本随组数、退回和任务数增加。`review_model` 可覆盖独立文本审核与回放判定的模型配置，凭据使用本阶段环境变量或框架配置，不写入 YAML。

默认不限制输入字符数，`max_input_chars: null`或省略该项均表示不检查字符上限。需要限制特定实验时，可在独立配置中显式设置整数。模型上下文错误保留接口原始异常，不自动截断输入。此项不改变步数、费用上限或已有结果目录的覆盖规则；`generalize`仍需新输出目录，不支持从审核断点续跑。

```bash
uv run --locked --extra dev pytest tests/run/test_govern_skills.py
```

本地确定性测试验证程序流程与约束；真实模型的泛化质量、轨迹判定质量和实际回放效果需要真实实验验证。

## 对比轨迹优化模式

`refine` 独立于基础泛化和知识库增强泛化。输入为同一 Agent 的两组 actions 格式预处理轨迹，以同名 JSON 文件交集配对；after 目录必须附带本次运行对应的完整 `SKILL.md` 快照。轨迹需包含 initial_input、turns、submission，不读取 evaluation 等附加字段或外部评分。动作输出中的本地测试反馈保留。全文评测信息不应混入初始输入或动作正文。

从本仓库目录运行：

```bash
uv run --locked python -m minisweagent.run.govern_skills refine \
  --before-dir ../data/<批次>/original/processed/actions/codex \
  --after-dir ../data/<批次>/replay/<Skill版本>/<轮次>/processed/actions/codex \
  --output-dir ../results/deepseek-v4.1-flash-1017/skill-governance/<批次>/refinement/r1
```

模型先逐题对比，两侧动作输出按需读取。程序按 Skill 汇总证据，仅对有修改建议的条目调用改写，再独立审核整份候选。审核可读取原动作输出，拒绝的条目恢复原文。无证据条目保留，数量和顺序不变。原 Skill 不覆盖。

提示词位于 governance/refinement/prompts.py，版本 1.0，沿用任务与材料、工作流与判断标准、约束与 bad cases、结构化提交四段框架。没有官方评测时只判断可观察行为，不宣称任务成功或因果收益。

输出 comparisons/、revisions/、trajectories/、review.json、refinement.json 和 SKILL.md。输出目录须为新目录；中断保留已有材料，第一版不提供续跑。支持现有 --config、--model 和独立 review_model。知识库配置不参与此模式。逐题分析、逐条改写和审核分别使用现有模型预算。

成对长轨迹建议传入 `--config src/minisweagent/config/skill_refinement.yaml`，将每个分析环节的步数上限设为 64。默认泛化配置为 16 步，可能在按需读取动作输出时提前耗尽。费用预算沿用原配置。失败目录保留，重新运行指定新目录。
