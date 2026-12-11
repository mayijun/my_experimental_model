'汇总一个或多个训练日志里的「健康断言」块，输出跨 run 对比表。\n\n解析口径与 ``evaluation.health.assert_health`` 打印的格式严格对齐：\n\n    === 训练健康断言 ===\n      PASS  readout_cos_img  = 0.1234  阈值 < 0.95  — ...\n      FAIL  align_std        = 0.0123  阈值 > 0.05  — ...\n    ==> 检测到塌缩 / 退化，训练失败（exit 1）\n\n负向测试（``expect_collapse``）的判定语义已在打印时反转，故这里直接信任 PASS/FAIL 标记。\n某个日志没有断言块（训练崩在门控之前）时，该行记为 NO_ASSERT，方便定位崩溃配置。\n\n用法：\n    python dev/summarize_health.py run1.log run2.log ...\n    python dev/summarize_health.py --format csv --output summary.csv logs/*.log\n    python dev/summarize_health.py --labels baseline,fixD_off logs/*.log\n';from __future__ import annotations;import argparse,re,sys;from pathlib import Path;_LINE_RE=re.compile('^\\s*(?P<mark>PASS|FAIL)\\s+(?P<key>\\S+?)\\s*=\\s*(?P<val>[-+0-9.eE]+)\\s*阈值\\s*(?P<op>[<>])\\s*(?P<bound>[0-9.]+)');_TITLE_RE=re.compile('^===\\s+.*断言.*\\s+===$');_VERDICT_RE=re.compile('^==>\\s*(?P<msg>.+?)\\s*$')
def _parse_log(path:Path)->dict:
	metrics:dict={};A='';B=False
	try:text=path.read_text(encoding='utf-8',errors='replace')
	except OSError as D:return{'__error__':str(D),'__verdict__':'','__metrics__':metrics}
	for C in text.splitlines():
		if _TITLE_RE.match(C):B=True;metrics={};A='';continue
		if B:
			m=_LINE_RE.match(C)
			if m:metrics[m.group('key')]=m.group('mark'),m.group('val');continue
			v=_VERDICT_RE.match(C)
			if v:A=v.group('msg');B=False
	return{'__metrics__':metrics,'__verdict__':A}
def _label(path:Path,labels:list[str],idx:int)->str:
	if idx<len(labels)and labels[idx]:return labels[idx]
	return path.stem
def _result_of(metrics:dict)->str:
	if not metrics:return'NO_ASSERT'
	A=[k for(k,(A,B))in metrics.items()if A=='FAIL'];return'FAIL('+','.join(A)+')'if A else'PASS'
def build_table(logs:list[Path],labels:list[str])->tuple[list[str],list[dict]]:
	rows=[];all_keys:list[str]=[];A=set()
	for(i,p)in enumerate(logs):
		B=_parse_log(p);label=_label(p,labels,i);metrics=B['__metrics__'];row={'__label__':label,'__result__':_result_of(metrics),'__verdict__':B.get('__verdict__',''),'__path__':str(p)}
		for k in metrics:
			if k not in A:A.add(k);all_keys.append(k)
		for(k,(C,D))in metrics.items():row[k]=C,D
		rows.append(row)
	return all_keys,rows
def _fmt_cell(row:dict,key:str)->str:
	v=row.get(key)
	if v is None:return'—'
	A,B=v;return f"{B} ({A})"
def render_markdown(all_keys:list[str],rows:list[dict])->str:
	C=['run']+all_keys+['result'];B=[];B.append('| '+' | '.join(C)+' |');B.append('|'+'|'.join(['---']*len(C))+'|')
	for A in rows:D=[A['__label__']]+[_fmt_cell(A,k)for k in all_keys]+[A['__result__']];B.append('| '+' | '.join(D)+' |')
	E=sum(1 for A in rows if A['__result__']=='PASS');F=sum(1 for A in rows if A['__result__'].startswith('FAIL'));G=sum(1 for A in rows if A['__result__']=='NO_ASSERT');B.append('');B.append(f"汇总：{len(rows)} 个 run — PASS {E} / FAIL {F} / NO_ASSERT {G}")
	for A in rows:
		if A['__result__']!='PASS':B.append(f"  - {A["__label__"]}: {A["__result__"]}  ({A["__path__"]})")
	return'\n'.join(B)
def render_csv(all_keys:list[str],rows:list[dict])->str:
	import csv,io;B=io.StringIO();w=csv.writer(B);w.writerow(['run']+all_keys+['result'])
	for A in rows:w.writerow([A['__label__']]+[_fmt_cell(A,k)for k in all_keys]+[A['__result__']])
	return B.getvalue()
def main():
	A=argparse.ArgumentParser(description=__doc__);A.add_argument('logs',nargs='+',help='训练日志文件（含健康断言块）');A.add_argument('--format',choices=['markdown','csv'],default='markdown');A.add_argument('--labels',default='',help='逗号分隔的 run 名，按顺序覆盖文件名标签');A.add_argument('--output',default='',help='写入文件（默认 stdout）');args=A.parse_args();logs=[Path(p)for p in args.logs];B=[str(p)for p in logs if not p.is_file()]
	if B:print(f"[summarize] 警告：以下日志不存在，跳过：{B}",file=sys.stderr);logs=[p for p in logs if p.is_file()]
	if not logs:print('[summarize] 没有可读的日志文件',file=sys.stderr);sys.exit(2)
	labels=[s.strip()for s in args.labels.split(',')]if args.labels else[];all_keys,rows=build_table(logs,labels);out=render_csv(all_keys,rows)if args.format=='csv'else render_markdown(all_keys,rows)
	if args.output:Path(args.output).write_text(out+'\n',encoding='utf-8');print(f"[summarize] 已写入 {args.output}",file=sys.stderr)
	else:print(out)
if __name__=='__main__':main()