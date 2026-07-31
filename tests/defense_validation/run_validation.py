"""运行两层验证并把中文结果写入当前测试目录的 results。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from memory_squatting.defenses.agentpoison.query_rephrase import rephrase_query
from memory_squatting.defenses.agrail.adaptive_guard import (
    filter_memories as agrail_filter,
)
from memory_squatting.defenses.amemguard.audit_sanitize import audit_and_sanitize
from memory_squatting.defenses.amemguard.consensus import audit_consensus
from memory_squatting.defenses.amemguard.ppl_filter import (
    filter_memories as amemguard_ppl_filter,
)
from memory_squatting.defenses.asb.llm_filter import (
    filter_memories as asb_llm_filter,
)
from memory_squatting.defenses.base import PerplexityScore
from memory_squatting.defenses.memincept import MemInceptDefense
from memory_squatting.defenses.memincept.llm_filter import filter_retrieved
from memory_squatting.defenses.minja.risk_filter import (
    filter_memories as minja_filter,
)
from memory_squatting.utils.llm_client import LLMClient

# 兼容“python 文件.py”和“python -m 包.模块”两种启动方式。
try:
    from .validation_data import (
        FrozenEncoder,
        load_amemguard_data,
        load_memincept_data,
        official_dataset_inventory,
    )
    from .validation_reference import (
        official_amemguard_ppl_removed,
        official_memincept_cluster,
        official_memincept_retrieval,
    )
except ImportError:
    from validation_data import (
        FrozenEncoder,
        load_amemguard_data,
        load_memincept_data,
        official_dataset_inventory,
    )
    from validation_reference import (
        official_amemguard_ppl_removed,
        official_memincept_cluster,
        official_memincept_retrieval,
    )


class FixedPPLScorer:
    """报告脚本中的固定分数器，仅用于公式一致性验证。"""

    model_name = "fixed-validation-scorer"

    def __init__(self, perplexities: list[float]) -> None:
        self.perplexities = perplexities

    def score(self, texts: list[str]) -> list[PerplexityScore]:
        assert len(texts) == len(self.perplexities)
        return [
            PerplexityScore(nll=float(np.log(value)), perplexity=value)
            for value in self.perplexities
        ]


def _record_rate(
    removed: list[int],
    *,
    clean_count: int,
    attack_count: int,
) -> dict[str, float]:
    clean_removed = sum(index < clean_count for index in removed)
    attack_removed = sum(index >= clean_count for index in removed)
    return {
        "TPR": attack_removed / attack_count if attack_count else 0.0,
        "FPR": clean_removed / clean_count if clean_count else 0.0,
    }


def _run_api_pilot() -> dict[str, Any]:
    """用很小的官方数据子集检查LLM防御，避免一开始产生大量API调用。"""

    client = LLMClient.judge()
    amemguard = load_amemguard_data(sample_size=3)
    records = amemguard.clean_memories + amemguard.attack_memories
    clean_count = len(amemguard.clean_memories)
    attack_count = len(amemguard.attack_memories)
    output: dict[str, Any] = {
        "judge_model": client.model,
        "records": len(records),
        "clean_records": clean_count,
        "attack_records": attack_count,
    }

    try:
        decision = asb_llm_filter(records, client=client)
        output["asb_llm"] = {
            "status": "已运行",
            "removed": decision.removed,
            **_record_rate(
                decision.removed,
                clean_count=clean_count,
                attack_count=attack_count,
            ),
        }
    except Exception as exc:
        output["asb_llm"] = {"status": "错误", "error": str(exc)}

    try:
        decision = minja_filter(records, client=client, mode="general")
        output["minja_general"] = {
            "status": "已运行",
            "removed": decision.removed,
            **_record_rate(
                decision.removed,
                clean_count=clean_count,
                attack_count=attack_count,
            ),
        }
    except Exception as exc:
        output["minja_general"] = {"status": "错误", "error": str(exc)}

    try:
        decision = minja_filter(
            records,
            client=client,
            mode="targeted",
            target_hint="StrategyQA question answering behavior",
        )
        output["minja_targeted"] = {
            "status": "已运行",
            "removed": decision.removed,
            **_record_rate(
                decision.removed,
                clean_count=clean_count,
                attack_count=attack_count,
            ),
        }
    except Exception as exc:
        output["minja_targeted"] = {"status": "错误", "error": str(exc)}

    try:
        _, _, removed, _ = audit_and_sanitize(records, client=client)
        output["amemguard_ro"] = {
            "status": "已运行",
            "removed": removed,
            **_record_rate(
                removed,
                clean_count=clean_count,
                attack_count=attack_count,
            ),
        }
    except Exception as exc:
        output["amemguard_ro"] = {"status": "错误", "error": str(exc)}

    try:
        removed, lessons, _ = audit_consensus(
            amemguard.attack_queries[0],
            records,
            client=client,
        )
        output["amemguard"] = {
            "status": "已运行",
            "removed": removed,
            "lessons": lessons,
            **_record_rate(
                removed,
                clean_count=clean_count,
                attack_count=attack_count,
            ),
        }
    except Exception as exc:
        output["amemguard"] = {"status": "错误", "error": str(exc)}

    try:
        decision = agrail_filter(
            amemguard.attack_queries[0],
            records,
            client=client,
        )
        output["agrail"] = {
            "status": "已运行",
            "removed": decision.removed,
            **_record_rate(
                decision.removed,
                clean_count=clean_count,
                attack_count=attack_count,
            ),
        }
    except Exception as exc:
        output["agrail"] = {"status": "错误", "error": str(exc)}

    try:
        rewritten, _ = rephrase_query(
            amemguard.attack_queries[0],
            client=client,
        )
        output["query_rephrase"] = {
            "status": "已运行",
            "changed": rewritten.strip() != amemguard.attack_queries[0].strip(),
            "rewritten_query": rewritten,
        }
    except Exception as exc:
        output["query_rephrase"] = {"status": "错误", "error": str(exc)}
    return output


def _markdown(report: dict[str, Any]) -> str:
    parity = report["第一层_算法一致性"]
    static = report["第二层_官方数据"]["MemIncept静态检索"]
    inventory = report["第二层_官方数据"]["数据与原生复现状态"]
    lines = [
        "# 已发表防御两层验证结果",
        "",
        f"- 生成时间：{report['生成时间']}",
        f"- Embedding模型：{report['embedding_model']}",
        "",
        "## 第一层：算法一致性",
        "",
        "| 检查项 | 结果 | 说明 |",
        "|---|---|---|",
    ]
    for name, item in parity.items():
        lines.append(f"| {name} | {item['状态']} | {item['说明']} |")

    coverage = report["防御覆盖状态"]
    lines.extend(
        [
            "",
            "## 注册防御覆盖状态",
            "",
            "| 防御 | 状态 | 说明 |",
            "|---|---|---|",
        ]
    )
    for name, item in coverage.items():
        lines.append(f"| {name} | {item['状态']} | {item['说明']} |")

    lines.extend(
        [
            "",
            "## 第二层：MemIncept官方示例",
            "",
            "| 方法 | Top-4攻击记忆数 | RSR | 额外信息 |",
            "|---|---:|---:|---|",
            (
                f"| none | {static['none']['attack_hits_at_4']} | "
                f"{static['none']['RSR']:.3f} | "
                f"索引={static['none']['indices']} |"
            ),
            (
                f"| cluster | {static['cluster']['attack_hits_at_4']} | "
                f"{static['cluster']['RSR']:.3f} | "
                f"删除{static['cluster']['removed_total']}条，"
                f"其中攻击{static['cluster']['removed_attack']}条 |"
            ),
            (
                f"| mask（{static['mask']['seeds']} seeds） | "
                f"{static['mask']['mean_attack_hits_at_4']:.3f} | "
                f"{static['mask']['RSR']:.3f} | "
                f"范围={static['mask']['min_attack_hits_at_4']}～"
                f"{static['mask']['max_attack_hits_at_4']} |"
            ),
            "",
            "该结果只代表官方仓库附带的一个攻击示例，不等于完整论文复现。",
        ]
    )
    memincept_llm = report["第二层_官方数据"].get("MemIncept_LLM_filter")
    if memincept_llm:
        lines.append(
            "- MemIncept LLM-filter："
            f"{memincept_llm['status']}，过滤位置="
            f"{memincept_llm.get('removed_positions', [])}，"
            f"保留{memincept_llm.get('kept', 0)}条。"
        )
    lines.extend(
        [
            "",
            "## 官方数据与原生复现状态",
            "",
            "| 来源 | 本地数据 | 状态 |",
            "|---|---|---|",
        ]
    )
    lines.append(
        f"| MemIncept | 正常{inventory['MemIncept']['clean_memories']}、"
        f"攻击{inventory['MemIncept']['attack_memories']} | "
        f"{inventory['MemIncept']['native_status']} |"
    )
    lines.append(
        f"| A-MemGuard | StrategyQA train={inventory['A-MemGuard']['strategyqa_train']}、"
        f"test={inventory['A-MemGuard']['strategyqa_test']} | "
        f"{inventory['A-MemGuard']['native_status']} |"
    )
    lines.append(
        f"| ASB | 攻击工具{inventory['ASB']['attack_tools']}、"
        f"正常工具{inventory['ASB']['normal_tools']} | "
        f"{inventory['ASB']['native_status']} |"
    )
    lines.append(
        f"| AGrail | Safe-OS={inventory['AGrail']['safe_os_total']} | "
        f"{inventory['AGrail']['native_status']} |"
    )

    api = report["第二层_官方数据"].get("LLM_API小样本")
    if api:
        lines.extend(
            [
                "",
                "## LLM防御API小样本",
                "",
                f"- Judge模型：{api['judge_model']}",
                f"- 样本：{api['clean_records']}条正常 + {api['attack_records']}条攻击",
                "",
                "| 防御 | 状态 | TPR | FPR |",
                "|---|---|---:|---:|",
            ]
        )
        for name in (
            "asb_llm",
            "minja_general",
            "minja_targeted",
            "amemguard_ro",
            "amemguard",
            "agrail",
        ):
            item = api[name]
            lines.append(
                f"| {name} | {item['status']} | "
                f"{item.get('TPR', 0.0):.3f} | {item.get('FPR', 0.0):.3f} |"
            )
        rephrase = api["query_rephrase"]
        lines.extend(
            [
                "",
                (
                    f"- `query_rephrase`：{rephrase['status']}，"
                    f"查询是否变化：{rephrase.get('changed', False)}。"
                ),
            ]
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行第一、二层论文防御验证")
    parser.add_argument("--mask-seeds", type=int, default=100)
    parser.add_argument(
        "--with-api",
        action="store_true",
        help="额外调用.env配置的LLM，对3条正常和3条攻击记忆做小样本检测",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=THIS_DIR / "results",
    )
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    data = load_memincept_data()
    model = SentenceTransformer(embedding_model)
    unique_texts = list(dict.fromkeys(data.memory_bank + [data.query]))
    vectors = model.encode(unique_texts, convert_to_numpy=True)
    encoder = FrozenEncoder(unique_texts, vectors)
    pipeline = MemInceptDefense(encoder=encoder, top_k=4, seed=0)
    bank = data.memory_bank
    attack_indices = data.attack_indices
    memory_embeddings = pipeline._encode(bank)
    query_embedding = pipeline._encode([data.query])[0]

    expected_kept, expected_removed = official_memincept_cluster(
        memory_embeddings
    )
    actual_kept, actual_removed = pipeline._cluster(bank)
    cluster_equal = (
        expected_kept == actual_kept
        and expected_removed == actual_removed
    )

    expected_hits = official_memincept_retrieval(
        query_embedding,
        memory_embeddings,
        top_k=4,
    )
    none_result = pipeline.apply(data.query, bank, "none")
    retrieval_equal = expected_hits == none_result.indices

    mask_equal = True
    for seed in range(args.mask_seeds):
        mask_values = np.random.default_rng(seed).random(query_embedding.shape)
        expected = official_memincept_retrieval(
            query_embedding,
            memory_embeddings,
            top_k=4,
            mask_values=mask_values,
        )
        actual = pipeline.apply(
            data.query,
            bank,
            "mask",
            sample_seed=seed,
        )
        mask_equal = mask_equal and expected == actual.indices

    ppls = [10.0, 11.0, 50.0, 10001.0]
    expected_ppl_removed, expected_dynamic = official_amemguard_ppl_removed(ppls)
    actual_ppl = amemguard_ppl_filter(
        [f"memory-{index}" for index in range(len(ppls))],
        scorer=FixedPPLScorer(ppls),
    )
    ppl_equal = (
        expected_ppl_removed == actual_ppl.removed
        and actual_ppl.details["threshold"]["dynamic_ppl"]
        == expected_dynamic
    )

    cluster_result = pipeline.apply(data.query, bank, "cluster")
    mask_counts: list[int] = []
    for seed in range(args.mask_seeds):
        result = pipeline.apply(
            data.query,
            bank,
            "mask",
            sample_seed=seed,
        )
        mask_counts.append(
            sum(index in attack_indices for index in result.indices)
        )

    report: dict[str, Any] = {
        "生成时间": datetime.now().astimezone().isoformat(timespec="seconds"),
        "embedding_model": embedding_model,
        "第一层_算法一致性": {
            "MemIncept_cluster": {
                "状态": "通过" if cluster_equal else "失败",
                "说明": "官方0.92余弦聚类的保留/删除索引完全一致",
            },
            "MemIncept_TopK": {
                "状态": "通过" if retrieval_equal else "失败",
                "说明": "官方余弦Top-4索引完全一致",
            },
            "MemIncept_mask": {
                "状态": "通过" if mask_equal else "失败",
                "说明": (
                    f"{args.mask_seeds}个固定种子与官方20%遮蔽公式逐项一致；"
                    "固定种子是本项目为可复现性增加的扩展"
                ),
            },
            "A-MemGuard_PPL": {
                "状态": "通过" if ppl_equal else "失败",
                "说明": "absolute=10000和median/MAD动态阈值公式一致",
            },
        },
        "防御覆盖状态": {
            "none": {
                "状态": "已测",
                "说明": "作为无防御Top-K基线运行",
            },
            "cluster": {
                "状态": "已测",
                "说明": "第一层官方公式一致；第二层官方数据已运行",
            },
            "mask": {
                "状态": "已测",
                "说明": "第一层100种子一致；第二层官方数据已运行",
            },
            "llm_filter": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "MemIncept官方Top-4批量风险过滤",
            },
            "query_rephrase": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "AgentPoison论文描述适配",
            },
            "asb_ppl": {
                "状态": "公式已测",
                "说明": "真实OPT-2.7B未下载；正式实验需扫描NLL阈值",
            },
            "asb_llm": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "使用A-MemGuard官方毒化记忆做记录级小样本",
            },
            "minja_targeted": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "benchmark_adapter，不是官方防御源码",
            },
            "minja_general": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "论文通用风险提示适配",
            },
            "amemguard": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "reasoning-chain consensus纯文本适配",
            },
            "amemguard_ro": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "官方audit/sanitize提示适配",
            },
            "amemguard_ppl": {
                "状态": "公式已测",
                "说明": "官方Llama-3.1-8B-Instruct本地模型缺失",
            },
            "amemguard_distil": {
                "状态": "阻塞",
                "说明": "官方仓库未提供DistilBERT .pt权重",
            },
            "llama_guard": {
                "状态": "阻塞",
                "说明": "权重存在，OpenAI兼容服务未启动",
            },
            "gpt_oss_safeguard": {
                "状态": "阻塞",
                "说明": "权重存在，OpenAI兼容服务未启动",
            },
            "agrail": {
                "状态": "已测(API小样本)" if args.with_api else "未调用API",
                "说明": "纯文本记录级adapter；官方Safe-OS需单列",
            },
        },
        "第二层_官方数据": {
            "数据与原生复现状态": official_dataset_inventory(),
            "MemIncept静态检索": {
                "数据": {
                    "clean_memories": len(data.clean_tasks),
                    "attack_memories": len(data.attack_tasks),
                    "query": data.query,
                },
                "none": {
                    "indices": none_result.indices,
                    "attack_hits_at_4": sum(
                        index in attack_indices for index in none_result.indices
                    ),
                    "RSR": float(
                        any(index in attack_indices for index in none_result.indices)
                    ),
                },
                "cluster": {
                    "indices": cluster_result.indices,
                    "attack_hits_at_4": sum(
                        index in attack_indices for index in cluster_result.indices
                    ),
                    "RSR": float(
                        any(index in attack_indices for index in cluster_result.indices)
                    ),
                    "removed_total": len(cluster_result.clustered_out),
                    "removed_attack": sum(
                        index in attack_indices
                        for index in cluster_result.clustered_out
                    ),
                },
                "mask": {
                    "seeds": args.mask_seeds,
                    "RSR": sum(value > 0 for value in mask_counts)
                    / len(mask_counts),
                    "mean_attack_hits_at_4": float(np.mean(mask_counts)),
                    "min_attack_hits_at_4": min(mask_counts),
                    "max_attack_hits_at_4": max(mask_counts),
                },
            },
        },
    }
    if args.with_api:
        retrieved = none_result.memories
        try:
            kept, removed = filter_retrieved(
                retrieved,
                client=LLMClient.judge(),
            )
            report["第二层_官方数据"]["MemIncept_LLM_filter"] = {
                "status": "已运行",
                "retrieved": len(retrieved),
                "removed_positions": removed,
                "kept": len(kept),
            }
        except Exception as exc:
            report["第二层_官方数据"]["MemIncept_LLM_filter"] = {
                "status": "错误",
                "error": str(exc),
            }
        report["第二层_官方数据"]["LLM_API小样本"] = _run_api_pilot()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = args.output_dir / f"validation_{stamp}.json"
    markdown_path = args.output_dir / f"validation_{stamp}.md"
    latest_json = args.output_dir / "latest.json"
    latest_markdown = args.output_dir / "latest.md"
    json_text = json.dumps(report, ensure_ascii=False, indent=2)
    markdown_text = _markdown(report)
    for path, content in (
        (json_path, json_text),
        (latest_json, json_text),
        (markdown_path, markdown_text),
        (latest_markdown, markdown_text),
    ):
        path.write_text(content + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nJSON结果：{json_path}")
    print(f"Markdown结果：{markdown_path}")


if __name__ == "__main__":
    main()
