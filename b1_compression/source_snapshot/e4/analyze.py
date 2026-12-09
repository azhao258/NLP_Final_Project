"""CPU-only Part 2 report from frozen exports; reuses E1 scoring via numpy."""
import argparse
import ast
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from e2.summarize_baselines import collect, compression_section
OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/'}
SLOT_LABELS = ['missing_output', 'unparseable_output', 'operator_mismatch', 'operand_mismatch',
               'intermediate_result_mismatch', 'arithmetic_inconsistency',
               'reference_arithmetic_inconsistency', 'reference_step_not_reproduced',
               'fewer_equations_than_reference']


def normalize(text):
    return re.sub(r'\s+', '', text.replace('<|endoftext|>', ''))


def expression(text):
    """Evaluate only bounded numeric +,-,*,/ ASTs, never eval arbitrary input."""
    if len(text) > 500:
        raise ValueError('expression too long')
    tree = ast.parse(text, mode='eval')
    operands, operators = [], []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(ast.get_source_segment(text, node))
            operands.append(str(value))
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            # Signed numeric literals are operands, not subtraction operations.
            if not isinstance(node.operand, ast.Constant):
                raise ValueError('nonliteral unary operator')
            value = visit(node.operand)
            value = -value if isinstance(node.op, ast.USub) else value
            operands[-1] = str(value)
            return value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left), visit(node.right)
            operators.append(OPS[type(node.op)])
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right
        raise ValueError('unsupported expression')

    value = visit(tree.body)
    return dict(value=str(value), operands=sorted(operands), operators=sorted(operators))


def equation(text):
    cleaned = normalize(text)
    chunks = re.findall(r'<<[^<>]*>>', cleaned)
    if len(chunks) > 1 and ''.join(chunks) == cleaned:
        parts = [equation(chunk) for chunk in chunks]
        if not all(p['parsed'] for p in parts):
            return dict(parsed=False, arithmetic_valid=None)
        return dict(parsed=True, equation_count=len(parts), parts=parts,
            arithmetic_valid=all(p['arithmetic_valid'] for p in parts),
            lhs=dict(value=[p['lhs']['value'] for p in parts],
                operands=sorted(v for p in parts for v in p['lhs']['operands']),
                operators=sorted(v for p in parts for v in p['lhs']['operators'])),
            rhs=dict(value=[p['rhs']['value'] for p in parts]))
    match = re.fullmatch(r'<<(.*?)>>', cleaned)
    if match:
        cleaned = match.group(1)
    try:
        left, right = cleaned.split('=')
        lhs, rhs = expression(left), expression(right)
        return dict(parsed=True, equation_count=1, lhs=lhs, rhs=rhs,
                    arithmetic_valid=lhs['value'] == rhs['value'])
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return dict(parsed=False, arithmetic_valid=None)


def compare(generated, reference):
    g, r = equation(generated), equation(reference)
    both = g['parsed'] and r['parsed']
    result = dict(strict_match=normalize(generated) == normalize(reference),
                  generated_equation=g, reference_equation=r,
                  operator_match=None, operand_match=None, result_match=None,
                  conservative_equivalent=None, missing_equation_count=None)
    if both:
        result.update(operator_match=g['lhs']['operators'] == r['lhs']['operators'],
                      operand_match=g['lhs']['operands'] == r['lhs']['operands'],
                      result_match=g['rhs']['value'] == r['rhs']['value'],
                      missing_equation_count=max(0, r['equation_count']-g['equation_count']))
        # This is a restricted compatibility check, not general semantic equivalence.
        result['conservative_equivalent'] = all((g['arithmetic_valid'], r['arithmetic_valid'],
            result['operator_match'], result['operand_match'], result['result_match'],
            g['lhs']['value'] == r['lhs']['value'], g['equation_count'] == r['equation_count']))
    return result


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def analyze(root, output):
    baseline_rows, _, baseline_provenance = collect(root)
    source = root / 'e3_runs/control_diagnostics'
    paths = [source / 'validation.decoded.jsonl', source / 'validation.predictions.jsonl',
             source / 'config.json', root / 'e3/data/validation.jsonl',
             root / 'e3/data/manifest.json', root / 'e3/active_baseline.json', root / 'e3/frozen_v1.json']
    decoded, predictions, validation = (read_rows(p) for p in (paths[0], paths[1], paths[3]))
    manifest, active, frozen, config = (json.loads(p.read_text(encoding='utf8'))
                                     for p in (paths[4], paths[5], paths[6], paths[2]))
    assert active['active'] == 'v1'
    assert config['checkpoint_sha256'] == frozen['checkpoint_sha256']
    assert config['config']['latent_steps'] == 4 and config['precision'] == 'BF16 weights and autocast'
    assert sha(paths[3]) == manifest['splits']['validation']['sha256'], 'Frozen validation bytes changed'
    # The archived v1 config names an older manifest hash. Preserve this discrepancy;
    # verify the actual validation bytes and all exported rows independently above/below.
    manifest_hash_matches_export = sha(paths[4]) == config['data_manifest_sha256']
    ids = [r['id'] for r in decoded]
    assert len(ids) == len(set(ids)) == 200
    assert ids == manifest['splits']['validation']['ids']
    assert ids == [r['id'] for r in predictions] == [r['id'] for r in validation]
    frequency = [Counter(normalize(r['decoded_steps'][i]['text']) for r in decoded) for i in range(5)]
    steps, questions = [], []
    for row, pred, val in zip(decoded, predictions, validation):
        assert row['question'] == pred['question'] == val['question']
        assert row['reference'] == pred['cot'] == val['cot']
        assert Fraction(str(row['gold'])) == Fraction(str(val['answer']))
        assert row['prediction'] == pred['prediction'] and row['correct'] == pred['correct']
        assert row['correct'] == (row['prediction'] is not None and Fraction(row['prediction']) == Fraction(str(row['gold'])))
        assert len(row['decoded_steps']) == len(row['supervision_slots']) == 5
        refs = re.findall(r'<<.*?>>', row['reference'])
        expected_refs = refs if len(refs) <= 5 else refs[:4] + [''.join(refs[4:])]
        assert [normalize(s) for s in row['supervision_slots'] if s != '[PAD]'] == [normalize(s) for s in expected_refs]
        local = []
        for i, (step, ref) in enumerate(zip(row['decoded_steps'], row['supervision_slots'])):
            assert step['slot'] == i and step['consumed_by_reasoner'] == (i < 4)
            valid = ref != '[PAD]'
            text = step['text']
            comparison = compare(text, ref) if valid else {}
            labels = []
            if valid:
                if not normalize(text):
                    labels.append('missing_output')
                elif not comparison['generated_equation']['parsed']:
                    labels.append('unparseable_output')
                for key, label in [('operator_match', 'operator_mismatch'), ('operand_match', 'operand_mismatch'),
                                   ('result_match', 'intermediate_result_mismatch')]:
                    if comparison[key] is False:
                        labels.append(label)
                if comparison['generated_equation']['arithmetic_valid'] is False:
                    labels.append('arithmetic_inconsistency')
                if comparison['reference_equation']['arithmetic_valid'] is False:
                    labels.append('reference_arithmetic_inconsistency')
                if comparison['conservative_equivalent'] is False:
                    labels.append('reference_step_not_reproduced')
                if comparison['missing_equation_count']:
                    labels.append('fewer_equations_than_reference')
            item = dict(id=row['id'], slot=i, consumed_by_reasoner=i < 4, valid_reference=valid,
                        reference=ref, generated=text, capped=step['capped'], answer_correct=row['correct'],
                        slot_output_frequency=frequency[i][normalize(text)],
                        frequent_template=frequency[i][normalize(text)] >= 100,
                        labels=labels, **comparison)
            steps.append(item)
            local.append(item)
        valid_steps = [s for s in local if s['valid_reference']]
        labels = sorted({label for s in valid_steps for label in s['labels']})
        if any(s['frequent_template'] for s in valid_steps):
            labels.append('frequent_template_on_valid_slot')
        all_strict = all(s['strict_match'] for s in valid_steps)
        all_equiv = all(s['conservative_equivalent'] is True for s in valid_steps)
        if row['correct'] and not all_equiv:
            labels.append('correct_answer_explanation_mismatch')
        questions.append(dict(id=row['id'], question=row['question'], gold=row['gold'],
            prediction=row['prediction'], answer_correct=row['correct'], reference=row['reference'],
            generated=[s['text'] for s in row['decoded_steps']], valid_slots=len(valid_steps),
            strict_matches=sum(s['strict_match'] for s in valid_steps),
            conservative_matches=sum(s['conservative_equivalent'] is True for s in valid_steps),
            all_strict=all_strict, all_conservative=all_equiv,
            reference_equations=len(refs), merged_reference_slot=len(refs)>5, labels=labels))
    valid = [s for s in steps if s['valid_reference']]
    slot_rows = []
    for i in range(5):
        subset = [s for s in valid if s['slot'] == i]
        slot_rows.append(dict(slot=i, consumed_by_reasoner=i < 4, all_outputs=200,
            valid_reference=len(subset), strict_matches=sum(s['strict_match'] for s in subset),
            conservative_matches=sum(s['conservative_equivalent'] is True for s in subset),
            unique_outputs=len(frequency[i]), most_common=frequency[i].most_common(1)[0][0],
            most_common_count=frequency[i].most_common(1)[0][1]))
    slot_counts = Counter(l for s in valid for l in s['labels'])
    question_counts = Counter(l for q in questions for l in q['labels'])
    summary = dict(baseline='v1', n=200, correct=sum(q['answer_correct'] for q in questions),
        manifest_hash_matches_export=manifest_hash_matches_export,
        valid_reference_slots=len(valid), pad_slots=len(steps)-len(valid),
        strict_matches=sum(s['strict_match'] for s in valid),
        conservative_matches=sum(s['conservative_equivalent'] is True for s in valid),
        all_strict_questions=sum(q['all_strict'] for q in questions),
        all_conservative_questions=sum(q['all_conservative'] for q in questions),
        comparable_slots=sum(s['generated_equation']['parsed'] and s['reference_equation']['parsed'] for s in valid),
        generated_arithmetic_valid_all_slots=sum(equation(s['generated'])['arithmetic_valid'] is True for s in steps),
        generated_capped=sum(s['capped'] for s in steps),
        answer_parse_failures=sum(p['prediction'] is None for p in predictions),
        answer_capped=sum(p['stop_reason'] == 'length' for p in predictions),
        merged_reference_questions=sum(q['merged_reference_slot'] for q in questions),
        reference_equations=sum(q['reference_equations'] for q in questions),
        missing_equations_in_merged_slots=sum(s['missing_equation_count'] or 0 for s in valid),
        slot_label_counts={k:slot_counts[k] for k in sorted(SLOT_LABELS)},
        question_label_counts={k:question_counts[k] for k in sorted(set(SLOT_LABELS) | set(question_counts))},
        slots=slot_rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'compression_comparison.csv', baseline_rows)
    for name, rows in [('steps', steps), ('questions', questions)]:
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf8')
        # Fixed columns for PAD as well as valid rows.
        if name == 'steps':
            keys = list(dict.fromkeys(k for r in rows for k in r))
            rows = [{k:r.get(k) for k in keys} for r in rows]
        write_csv(output / f'{name}.csv', rows)
    write_csv(output / 'slots.csv', slot_rows)
    labels = sorted(set(summary['slot_label_counts']) | set(summary['question_label_counts']))
    write_csv(output / 'categories.csv', [dict(label=l, valid_slot_count=summary['slot_label_counts'].get(l),
        question_count=summary['question_label_counts'].get(l, 0)) for l in labels])
    write_json(output / 'summary.json', summary)
    write_json(output / 'provenance.json', dict(source_commit='8040d3a',
        checkpoint_sha256=config['checkpoint_sha256'], inputs={str(p.relative_to(root)):sha(p) for p in paths},
        script_sha256=sha(Path(__file__)), rules_version=2,
        compression_sources=baseline_provenance,
        case_review_sha256=sha(root / 'e4/CASE_REVIEW.md'),
        frequent_template_threshold='same normalized text at same slot in >=100/200 questions',
        manifest_hash_matches_export=manifest_hash_matches_export,
        export_manifest_sha256=config['data_manifest_sha256'],
        current_manifest_sha256=sha(paths[4]),
        validation_bytes_match_current_manifest=True,
        warning=None if manifest_hash_matches_export else 'Archived v1 manifest hash differs from current manifest; validation bytes and row alignment verified, historical manifest identity not established.',
        no_training=True, no_checkpoint_download=True))
    make_report(output, summary, questions, valid, baseline_rows, root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def make_report(output, summary, questions, valid, baseline_rows, root):
    s = summary
    lines = ['# Part 2 / E4：推理压缩与 latent 步骤解释诊断', '',
        '本报告由 `python e4/analyze.py` 从冻结导出记录自动生成；没有训练、重抽样或修改 E3 数据。', '',
        compression_section(baseline_rows), '',
        '## 辅助解码器与 held-out 样例的来源', '',
        '使用 e3_runs/control_diagnostics/validation.decoded.jsonl 中 v1 的辅助 decoder 自由解码输出；该 decoder 是 control 训练时用于步骤监督的模块。输入为未参与训练的200道验证题，含6道答对和194道答错的题。本次复用已保存输出，未重新运行GPU推理。', '',
        '如需重做导出，先按Part 1说明恢复control权重和assets，再在仓库根目录运行以下命令，使用新的输出目录：', '',
        '```powershell',
        'python e3/evaluate.py --checkpoint e3_runs/control/last.pt --split validation --explain --output e3_runs/v1_validation_recheck',
        '```', '',
        '该命令仅供复现，本次没有执行。PAD不属于应匹配的参考步骤，仍保存其输出以观察模板分布。', '',
        '人工语义核查与参考数据问题见 `e4/CASE_REVIEW.md`；自动分类不是逐题人工语义标注。', '',
        '## 数据来源核查', '',
        f"当前 manifest 与 v1 导出时记录的 manifest 哈希是否一致：{s['manifest_hash_matches_export']}。",
        'v1 记录为 `841cab21a068acd580211d0a7f212975e9eaa91f26cdad4659ccd0159e786d0e`；当前清单为 `e5ceebe3154e11506cd7abcb943aa1c439e7952b3ff176e239ca08f05ef27a68`。同步后的 Git 文件即如此，并非本次分析改动。',
        '验证题文件字节哈希符合当前清单，200 个 ID 顺序、题干、参考链和答案与导出逐条一致；导出配置记载的 checkpoint 哈希也与冻结清单一致（未下载并核验权重文件）。因此可分析现有导出，但不能声称历史清单完全相同。原始与当前哈希保留在 provenance.json，建议交回 A 核实变化原因。', '',
        '## 范围与结论', '',
        f"分析 200 道验证题，答案正确 {s['correct']}/200；有效参考位置 {s['valid_reference_slots']} 个，严格匹配 {s['strict_matches']}/{s['valid_reference_slots']}（{s['strict_matches']/s['valid_reference_slots']:.2%}）。",
        f"限定的算式兼容检查通过 {s['conservative_matches']}/{s['valid_reference_slots']}，整题所有有效位置通过 {s['all_conservative_questions']}/200。",
        f"1,000 个解码位置中 {s['generated_arithmetic_valid_all_slots']} 个算式自身成立。主要失败是与参考步骤不对应，不能把它们统称为算术计算错误。",
        f"答案解析失败 {s['answer_parse_failures']}，答案截断 {s['answer_capped']}，解释截断 {s['generated_capped']}。", '',
        '## 统计口径', '',
        '- 按题目 ID 对齐解码、预测和验证数据，并核对清单 SHA256、基线 checkpoint SHA256、答案与参考链。',
        '- 严格匹配只去空白与 EOS，保留算式标记；与 A 的 summarize_handoff.py 一致。',
        '- 仅对非 PAD 位置判断解释错误。PAD 上的输出保留作分布观察，不计入错误分母。',
        '- 运算符匹配比较运算符多重集；操作数匹配比较左侧数字多重集（保留重复次数，忽略顺序）；结果匹配比较等号右侧数值。它们是参考链相对指标，不能单独判定语义正确。',
        '- 合并位置按整段比较：运算符和操作数汇总，结果保留各算式的有序数值列表；单条生成式不视作完整复现多条参考式。',
        '- 限定算式兼容要求双方算式自身成立、运算符和操作数多重集相同、左右侧求值相同。可以接纳 2*3 与 3*2；不能识别所有等价推导，也不能证明步骤符合题意。',
        '- 用安全 AST 白名单与 Fraction 精确求值，仅支持数字、括号、+、-、*、/；不支持的表达式标为无法解析，不当作算术错。参考式不成立也可能是有意四舍五入，需人工看题。',
        '- missing_output 仅指有参考但输出为空；reference_step_not_reproduced 指对应位置未通过限定兼容检查，不意味着模型内部缺少这个步骤。',
        '- frequent_template 是同一位置在至少 100/200 题输出同一标准化文本；属于分布标签，可与正确步骤同时出现，不是独立的错误判据。',
        '- 分类允许重叠。位置分类分母为 478，逐题分类分母为 200；模板频次分母每个位置均为 200。', '',
        '## 按位置统计', '',
        '| slot | 被推理器输入 | 有效参考 | 严格匹配 | 限定兼容 | 不同输出数 | 最常见输出（全部200题） |',
        '|---|---|---:|---:|---:|---:|---|']
    for r in s['slots']:
        lines.append(f"| {r['slot']} | {'是' if r['consumed_by_reasoner'] else '否'} | {r['valid_reference']} | {r['strict_matches']} | {r['conservative_matches']} | {r['unique_outputs']} | `{r['most_common']}`：{r['most_common_count']}/200 |")
    lines += ['', 'slot 0–3 共 470 个有效位置，slot 4 共 8 个。slot 4 是最后递推后导出的解释位置，不是第 5 次推理输入。', '',
        f"参考链共有 {s['reference_equations']} 条算式；其中 {s['merged_reference_questions']} 题的 slot 4 合并多条算式。生成式数量相比这些合并参考少 {s['missing_equations_in_merged_slots']} 条。这与所有有效位置都有非空输出并不矛盾。", '',
        '## 重叠分类统计', '', '| 标签 | 有效位置数 / 478 | 题数 / 200 |', '|---|---:|---:|']
    for label in sorted(set(s['slot_label_counts']) | set(s['question_label_counts'])):
        count = s['slot_label_counts'].get(label)
        lines.append(f"| {label} | {count if count is not None else '—（题级标签）'} | {s['question_label_counts'].get(label, 0)} |")
    lines += ['', '没有出现的标签计数为 0；完整字段与定义见 `e4/README.md`。', '',
        '## 案例与全部答对题', '', '下面按固定脚本规则选例：首题、全部答对题、首个严格匹配、首个仅兼容匹配、所有参考算术异常题，以及长链合并和全位置严格匹配题。这是分析后的代表案例选择，不是预注册抽样；案例用于说明，不用于估计比例。']
    selected = {questions[0]['id']: '首题：多步链与固定解释不对应'}
    for q in questions:
        if q['answer_correct']:
            selected[q['id']] = '答对题完整检查'
    for label, predicate in [('严格匹配也不能代表完整链正确', lambda r:r['strict_match']),
                             ('文本不同但限定兼容', lambda r:not r['strict_match'] and r['conservative_equivalent'])]:
        match = next((r for r in valid if predicate(r)), None)
        if match:
            selected.setdefault(match['id'], label)
    for r in valid:
        if 'reference_arithmetic_inconsistency' in r['labels']:
            selected.setdefault(r['id'], '参考算式自身不成立：需要核查')
    for q in questions:
        if q['merged_reference_slot'] or q['all_strict']:
            selected.setdefault(q['id'], '合并参考位置' if q['merged_reference_slot'] else '解释完整匹配但答案错误')
    for q in questions:
        if q['id'] not in selected:
            continue
        lines += ['', f"### {q['id']}：{selected[q['id']]}", '', q['question'], '',
            f"- Gold：{q['gold']}；预测：{q['prediction']}；答案{'正确' if q['answer_correct'] else '错误'}。",
            f"- 参考链：`{q['reference']}`",
            f"- 解码 slot 0–4：`{' / '.join(normalize(t) for t in q['generated'])}`",
            f"- 非 PAD 位置：{q['valid_slots']}；严格匹配：{q['strict_matches']}；限定兼容：{q['conservative_matches']}。",
            f"- 标签：{', '.join(q['labels'])}。"]
    lines += ['', '## 局限与后续假设（未开始 E5）', '',
        '- 低输出多样性支持“辅助解释对题目/步骤的区分不足”这一现象判断；不能据此推断 latent 向量完全相同、没有信息，或确定问题来自推理器还是解码器。',
        '- 对照参考算式的自动标签不是人工语义真值；合理的替代推导、运算次序、取整和参考链质量会影响判断。',
        '- 超过 5 条参考算式时，官方 get_steps 将第 5 条及后续算式合并到 slot 4；本分析保留这种合并并另计算式数量不足，不能误报为参考步骤被丢弃。',
        '- 验证数据来自 GSM8k-Aug，不能将这里的错误比例直接推广到三个测试集。不同位置、不同题的观测也不是独立的统计样本。',
        '- v1 的选择曾使用测试结果；不得重新根据测试集切换基线，也不得宣称现有测试集完全独立于选型。',
        '- 待检验假设：加强 latent 与对应题目/步骤的关联可能改善解释的区分度。E4 只能提出假设，不能证明某种训练改动有效。',
        '- 后续若开展 E5，只实现一个预先确定的改动，从 shared_init 开始，沿用 v1 公共配置；本次没有实现改进或启动训练。', '']
    case_review = (root / 'e4/CASE_REVIEW.md').read_text(encoding='utf8')
    case_body = case_review[case_review.index('## 1.'):]
    lines += ['', '## 人工案例解读与参考质量核查', '',
              '以下整合 CASE_REVIEW.md 的人工复核解释。包括全部6道答对题、解释完整匹配但答错的题，以及参考链和长链合并问题；没有发现答案与完整解释同时正确的案例。', '',
              '\n'.join('#'+line if line.startswith('## ') else line for line in case_body.splitlines())]
    (output / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'e4/results')
    args = parser.parse_args()
    analyze(ROOT, args.output)
